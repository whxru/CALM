import ast
import copy
import re
import json
import inspect
try:
    from trl import GRPOTrainer as RLTrainer
except ImportError:
    class RLTrainer:
        def __init__(self, *args, **kwargs):
            raise ImportError("trl is not installed, so RLTrainer cannot be used.")
from datasets import Dataset
import openai
import traceback
import numpy as np
import torch
from args import Args as CALM_ARGS

import os
from os import path
import importlib
from heuristic import HeuristicPolicy
from utils import extract_function_from_string, dedent, extract_first_double_braced, extract_idea_description, get_code, idea_distance
import ray

cfp = path.abspath(path.dirname(__file__))

class Prompt:

    def __init__(self, prompt):
        self.prompt = prompt
        self.base_codes = get_code(prompt)
        if not isinstance(self.base_codes, list):
            self.base_codes = [self.base_codes]
        self.n_calls = 0
        self.last_used_epoch = 0
        self.trials = {}
        
        self.feasible_algo_generated = False
        self.best_generated_algo_perf = -float('inf')
        self.statuses = []

    @property
    def op(self):
        if self.is_injection:
            return "injection"
        if self.is_crossover:
            return "crossover"
        if self.is_simplification:
            return "simplify"
        if self.is_creation:
            return "create"
        basic_mod = 'For the following algorithm, identify '
        if (basic_mod + 'a fixed, instance-independent decision rule') in self.prompt:
            return 'replacement_ins'
        if (basic_mod + 'a key hyper-parameter expressed as either a constant literal or a stationary variable') in self.prompt:
            return 'replacement_hyp'
        if (basic_mod + 'a fragment that assigns equal or near-equal credits to multiple elements') in self.prompt:
            return 'replacement_crd'
        return 'initialization'

    @property
    def is_creation(self):
        return 'Be very creative and inventive. Generate an efficient algorithm following the template below' in self.prompt
    @property
    def is_injection(self):
        return "Inject a novel, meaningful component into the following algorithm. The component may be self-devised or inspired by ideas from other domains or problems." in self.prompt
    
    @property
    def is_crossover(self):
        return "Please generate a new algorithm that is motivated by the following algorithms but performs better on any same instance" in self.prompt

    @property
    def is_replacement(self):
        return "For the following algorithm, identify" in self.prompt
    
    @property
    def is_simplification(self):
        return "Please create a simplified and more elegant version of an algorithm by distilling and refining the core ideas" in self.prompt

    @property
    def status_str(self):
        if not self.feasible_algo_generated:
            return 'no feasible child'
        return f'best child performance {self.best_generated_algo_perf:.6f}'

    def record_trial(self, trial):
        self.n_calls += 1
        n_epoch = trial.pop('n_epoch')
        self.last_used_epoch = max(self.last_used_epoch, n_epoch)
        self.trials.setdefault(n_epoch, []).append(trial)
        if not isinstance(trial['performance'], str):
            self.feasible_algo_generated = True
            self.best_generated_algo_perf = max(self.best_generated_algo_perf, trial['performance'])
        self.statuses.append({
            'n_epoch': n_epoch,
            'status': self.status_str,
            'is_revisit': trial.get('is_revisit', False),
        })

    def age(self, curr_epoch):
        return curr_epoch - self.last_used_epoch

    def __hash__(self):
        return hash(self.prompt)
    def __eq__(self, other):
        if isinstance(other, Prompt):
            return self.prompt == other.prompt  # Compare based on `prompt`
        elif isinstance(other, str):
            return self.prompt == other  # Compare with string directly
        return False
    
@ray.remote
def evaluate_code(algo, instances):
    try:
        return algo.run_one_episode_sync(instances)
    except:
        print(traceback.format_exc())
        return 'code_bug'


class NumericLiteralMutator(ast.NodeTransformer):
    def __init__(self, target_id, new_value):
        self.target_id = target_id
        self.new_value = new_value

    def visit_Constant(self, node):
        if getattr(node, '_numeric_refine_id', None) == self.target_id:
            return ast.copy_location(ast.Constant(value=self.new_value), node)
        return node


class Trainer(RLTrainer):
    def __init__(self,
            calm_args: CALM_ARGS,
            model,
            tokenizer=None,
            **kwargs
        ):
        self.problem_name = calm_args.problem_name
        self.calm_args = calm_args
        algorithm_template_fp = self.calm_args.template_fp if path.exists(self.calm_args.template_fp) else path.join(cfp, 'configs', self.problem_name, 'template.py')
        if path.exists(algorithm_template_fp):
            self.algorithm_template = open(algorithm_template_fp, 'r').read()
        self.expected_signature = self.extract_expected_signature()
        self.problem = importlib.import_module(f'problems.{self.problem_name}')
        self.env = self.problem.Environment()
        self.instances = self.env.training_dataset()
        self.model = model
        self.tokenizer = tokenizer

        self.algos = None
        self.seed_algos = []
        self.age_stuck = 0
        self.rs = np.random.RandomState(calm_args.seed)
        self.evaluations_used = 0
        
        self.n_prompts = calm_args.n_prompts
        self.population_size = calm_args.population_size

        save_root = self.calm_args.save_root
        if save_root == '':
            save_root = path.join(cfp, 'calm_saved')
        elif not path.isabs(save_root):
            save_root = path.abspath(path.join(cfp, save_root))
        self.save_dir = path.join(save_root, self.problem_name, self.calm_args.log_name)
        os.makedirs(self.save_dir, exist_ok=True)
        ray_tmp_dir = os.environ.get('CALM_RAY_TMPDIR', path.join(self.save_dir, 'ray_tmp'))
        os.makedirs(ray_tmp_dir, exist_ok=True)
        os.environ.setdefault('RAY_TMPDIR', ray_tmp_dir)
        self.log_dir = path.join(self.save_dir, 'output.log')

        self.used_prompts = []
        self.last_revisited_prompts = []
        self.injected_components = []
        self.seen_code_signatures = set()
        self.seen_performance_profiles = []
        self.numeric_refine_attempted = set()
        self.messages = []
        self.log_step = 0

        self.train_epoch = 0

        self.prepare_dataset()

        self.online = isinstance(self.model, str)
        self.local_generation_only = (not self.online) and (not self.calm_args.enable_grpo)
        if self.online:
            assert self.calm_args.api_key != '' and self.calm_args.base_url != '', 'To use API-based CALM, please provide your OpenAI API key and base URL in the config file.'
            self.client = openai.OpenAI(
                api_key=self.calm_args.api_key,
                base_url=self.calm_args.base_url,
            )
            assert self.client is not None
        elif not self.local_generation_only:
            super().__init__(
                model=self.model,
                train_dataset=self.train_dataset,
                reward_funcs=self.reward_func,
                **kwargs
            )
    
    @property
    def best_perf(self):
        if len(self.algos) > 0:
            return np.max([a.perf for a in self.algos])
        return -float('inf')

    def log_info(self, log_msg):
        with open(self.log_dir, 'a+') as fp:
            fp.write(f"<Epoch {self.train_epoch} / Step {self.log_step}> " + str(log_msg) + '\n')

    def extract_expected_signature(self):
        if not hasattr(self, 'algorithm_template'):
            return None
        template_func = extract_function_from_string(self.algorithm_template)
        if template_func is None:
            return None
        return inspect.signature(template_func)

    def matches_expected_signature(self, func):
        if self.expected_signature is None:
            return True
        return inspect.signature(func) == self.expected_signature

    def profile_reward_stats(self, algo, base_algo):
        if algo.perfs is None or base_algo.perfs is None:
            return None
        algo_perfs = np.ravel(np.asarray(algo.perfs, dtype=float))
        base_perfs = np.ravel(np.asarray(base_algo.perfs, dtype=float))
        if algo_perfs.shape != base_perfs.shape or algo_perfs.size == 0:
            return None
        deltas = algo_perfs - base_perfs
        if not np.all(np.isfinite(deltas)):
            return None
        scale = max(np.max(np.abs(base_perfs)), np.max(np.abs(algo_perfs)), 1e-10)
        return {
            'mean_delta': float(np.mean(deltas)),
            'worst_delta': float(np.min(deltas)),
            'non_worse_fraction': float(np.mean(deltas >= -1e-12)),
            'scale': float(scale),
        }

    def passes_profile_reward_gate(self, stats):
        if stats is None:
            return True
        required_fraction = float(np.clip(
            getattr(self.calm_args, 'profile_reward_gate_non_worse_fraction', 0.75),
            0.0,
            1.0,
        ))
        worst_tolerance = max(0.0, float(getattr(self.calm_args, 'profile_reward_gate_worst_tolerance', 0.0)))
        return (
            stats['mean_delta'] > 0.0
            and stats['non_worse_fraction'] >= required_fraction
            and stats['worst_delta'] >= -worst_tolerance * stats['scale']
        )

    def profile_reward_bonus(self, algo, base_algo, stats=None):
        max_bonus = max(0.0, float(getattr(self.calm_args, 'profile_reward_max_bonus', 0.0)))
        if max_bonus <= 0.0:
            return 0.0
        if stats is None:
            stats = self.profile_reward_stats(algo, base_algo)
        if stats is None:
            return 0.0
        required_fraction = float(np.clip(getattr(self.calm_args, 'profile_reward_non_worse_fraction', 0.5), 0.0, 1.0))
        bonus = 0.0
        if stats['worst_delta'] > 0:
            weight = max(0.0, float(getattr(self.calm_args, 'profile_reward_worst_weight', 0.0)))
            bonus += weight * min(1.0, stats['worst_delta'] / stats['scale'])
        if stats['mean_delta'] > 0 and stats['non_worse_fraction'] >= required_fraction:
            weight = max(0.0, float(getattr(self.calm_args, 'profile_reward_consistency_weight', 0.0)))
            bonus += weight * stats['non_worse_fraction'] * min(1.0, stats['mean_delta'] / stats['scale'])
        return min(max_bonus, bonus)

    def code_signature(self, code):
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node.name = '__candidate__'
            return ast.dump(tree, include_attributes=False)
        except SyntaxError:
            compact_lines = [line.strip() for line in code.splitlines() if line.strip()]
            return '\n'.join(compact_lines)

    def performance_profile_signature(self, perfs):
        profile = np.ravel(perfs).astype(float)
        if profile.size == 0 or not np.all(np.isfinite(profile)):
            return None
        return profile

    def is_seen_performance_profile(self, perfs):
        tolerance = float(getattr(self.calm_args, 'archive_profile_tolerance', -1.0))
        if tolerance < 0:
            return False
        profile = self.performance_profile_signature(perfs)
        if profile is None:
            return False
        for seen_profile in self.seen_performance_profiles:
            if profile.shape == seen_profile.shape and np.max(np.abs(profile - seen_profile)) <= tolerance:
                return True
        return False

    def record_performance_profile(self, perfs):
        profile = self.performance_profile_signature(perfs)
        if profile is not None:
            self.seen_performance_profiles.append(profile.copy())

    def numeric_literal_variants(self, code, max_variants):
        if max_variants <= 0:
            return []
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []

        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[id(child)] = parent

        def has_ancestor(node, ancestor_type):
            parent = parents.get(id(node))
            while parent is not None:
                if isinstance(parent, ancestor_type):
                    return True
                parent = parents.get(id(parent))
            return False

        targets = []
        for target_id, node in enumerate(ast.walk(tree)):
            if not isinstance(node, ast.Constant):
                continue
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                continue
            value = float(node.value)
            if not np.isfinite(value) or abs(value) > 1e9:
                continue
            if has_ancestor(node, (ast.Subscript, ast.Slice)):
                continue
            node._numeric_refine_id = target_id
            targets.append((target_id, value))

        if not targets:
            return []

        target_order = self.rs.permutation(len(targets))
        factor_choices = np.array([0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0], dtype=float)
        zero_choices = np.array([-1.0, -0.5, 0.5, 1.0], dtype=float)
        variants = []
        variant_signatures = set()
        for target_pos in target_order:
            target_id, value = targets[int(target_pos)]
            if value == 0:
                proposals = list(zero_choices[self.rs.permutation(len(zero_choices))])
            else:
                proposals = [value * float(f) for f in factor_choices[self.rs.permutation(len(factor_choices))]]
            for new_value in proposals:
                if new_value == value or not np.isfinite(new_value):
                    continue
                mutated_tree = copy.deepcopy(tree)
                mutated_tree = NumericLiteralMutator(target_id, float(new_value)).visit(mutated_tree)
                ast.fix_missing_locations(mutated_tree)
                try:
                    variant_code = ast.unparse(mutated_tree)
                except Exception:
                    continue
                variant_key = self.code_signature(variant_code)
                if variant_key in variant_signatures:
                    continue
                variant_signatures.add(variant_key)
                variants.append(variant_code)
                if len(variants) >= max_variants:
                    return variants
        return variants

    def run_numeric_refinement(self, candidate_parents, variants_per_parent=None, top_k=None, parent_limit=None, source_label='NUMERIC_REFINE'):
        if variants_per_parent is None:
            variants_per_parent = self.calm_args.numeric_refine_variants
        variants_per_parent = max(0, int(variants_per_parent))
        if variants_per_parent <= 0 or self.evaluations_used >= self.calm_args.evaluation_budget:
            return []

        if parent_limit is None:
            parent_limit = self.calm_args.numeric_refine_parent_limit
        parent_limit = max(1, int(parent_limit))
        if top_k is None:
            top_k = self.calm_args.numeric_refine_top_k
        top_k = max(0, int(top_k))
        archive_parents = self.algos[:top_k] if top_k > 0 else []
        parent_pool = [a for a in list(candidate_parents) + list(archive_parents) if getattr(a, 'perf', None) is not None]
        parent_pool = sorted(parent_pool, key=lambda a: a.perf, reverse=True)

        unique_parents = []
        seen_parent_keys = set()
        seen_parent_profiles = []
        profile_tolerance = float(getattr(self.calm_args, 'numeric_refine_parent_profile_tolerance', -1.0))
        for parent in parent_pool:
            parent_key = getattr(parent, 'code_key', None) or self.code_signature(parent.code)
            if parent_key in seen_parent_keys:
                continue
            if profile_tolerance >= 0 and getattr(parent, 'perfs', None) is not None:
                parent_profile = np.ravel(parent.perfs).astype(float)
                is_duplicate_profile = any(
                    parent_profile.shape == seen_profile.shape
                    and np.max(np.abs(parent_profile - seen_profile)) <= profile_tolerance
                    for seen_profile in seen_parent_profiles
                )
                if is_duplicate_profile:
                    continue
                seen_parent_profiles.append(parent_profile.copy())
            seen_parent_keys.add(parent_key)
            unique_parents.append(parent)
            if len(unique_parents) >= parent_limit:
                break

        variant_algos = []
        variant_parents = []
        batch_signatures = set()
        for parent in unique_parents:
            parent_key = getattr(parent, 'code_key', None) or self.code_signature(parent.code)
            parent_attempt_key = (parent_key, self.log_step)
            if parent_attempt_key in self.numeric_refine_attempted:
                continue
            self.numeric_refine_attempted.add(parent_attempt_key)
            n_parent_variants = 0
            for variant_code in self.numeric_literal_variants(parent.code, variants_per_parent * 8):
                variant_key = self.code_signature(variant_code)
                if variant_key in self.seen_code_signatures or variant_key in batch_signatures:
                    continue
                step_func = extract_function_from_string(variant_code)
                if step_func is None or not self.matches_expected_signature(step_func):
                    continue
                algo = HeuristicPolicy(step_func, name=f"numeric_refine({self.log_step})", problem_name=self.problem_name)
                algo.code = variant_code
                algo.code_key = variant_key
                algo.idea = "The idea of the algorithm is to preserve a strong implementation while locally perturbing one numeric literal and keeping the same code structure."
                algo.name = f"numeric_refine({self.log_step})"
                algo.birth = self.log_step
                algo.response = ''
                algo.parent_prompt_type = 'numeric_refine'
                variant_algos.append(algo)
                variant_parents.append(parent)
                batch_signatures.add(variant_key)
                n_parent_variants += 1
                if n_parent_variants >= variants_per_parent:
                    break

        remaining_evaluations = self.calm_args.evaluation_budget - self.evaluations_used
        if remaining_evaluations <= 0:
            return []
        if len(variant_algos) > remaining_evaluations:
            variant_algos = variant_algos[:remaining_evaluations]
            variant_parents = variant_parents[:remaining_evaluations]
        if not variant_algos:
            return []

        self.evaluations_used += len(variant_algos)
        running_results = ray.get([evaluate_code.remote(algo, self.instances) for algo in variant_algos])
        refined_algos = []
        for algo, parent, running_res in zip(variant_algos, variant_parents, running_results):
            if isinstance(running_res, str):
                self.log_info(f"{source_label} | Based on: [{parent.sid}] | Result: code_bug | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
                continue
            if 'random' in algo.code or 'np.random' in algo.code:
                self.log_info(f"{source_label} | Based on: [{parent.sid}] | Result: random_algorithm | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
                continue
            perfs = np.array(running_res['performance'])
            perf = float(np.mean(perfs))
            algo.perf = perf
            algo.perfs = perfs.copy()
            self.seen_code_signatures.add(algo.code_key)
            if self.is_seen_performance_profile(perfs):
                self.log_info(f"{source_label} | Based on: [{parent.sid}] | Result: duplicate_performance_profile | Perf: {perf:.6f} | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
                continue
            self.record_performance_profile(perfs)
            is_new_best = perf > self.best_perf
            is_new = algo not in self.algos
            if is_new:
                self.algos.append(algo)
                refined_algos.append(algo)
            is_better = perf > parent.perf
            self.log_info(f"{source_label} | Based on: [{parent.sid}] | Perf: {perf:.6f} | New Best: {is_new_best} | Better than parent: {is_better} | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
            if is_new_best:
                self.age_stuck = 0
                self.log_info(f"New best performance: {perf} at step {self.log_step} by {algo.name}")
                self.log_info(f"Idea: {algo.idea}")
                os.makedirs(path.join(self.save_dir, 'algos'), exist_ok=True)
                with open(path.join(self.save_dir, 'algos', f"S{self.log_step}_{algo.sid}.py"), 'w+') as fp:
                    fp.write(algo.code)
        return refined_algos

    def save_trace(self):
        prompt_trace = [
            {
                'prompt': prompt.prompt,
                'op': prompt.op,
                'n_calls': prompt.n_calls,
                'best_generated_algo_perf': prompt.best_generated_algo_perf,
                'statuses': prompt.statuses,
            }
            for prompt in self.used_prompts
        ]
        algo_trace = []
        for algo in self.algos:
            algo_trace.append({
                'name': algo.name,
                'perf': None if algo.perf is None else float(algo.perf),
                'perfs': [] if algo.perfs is None else [float(x) for x in np.ravel(algo.perfs)],
                'idea': algo.idea,
                'birth': algo.birth,
                'parent_prompt_type': algo.parent_prompt_type,
                'code': algo.code,
            })
        with open(path.join(self.save_dir, 'trace.json'), 'w') as fp:
            json.dump({
                'log_step': self.log_step,
                'train_epoch': self.train_epoch,
                'evaluations_used': self.evaluations_used,
                'prompts': prompt_trace,
                'algos': algo_trace,
            }, fp, indent=2)
        
    def min_performance_distance(self, algo, population):
        d = np.min([abs(algo.perf - a.perf) for a in population])
        scale = abs(population[0].perf - population[-1].perf)
        return d / scale
    
    def prepare_dataset(self):

        dataset_dict = {"prompt": []}

        if self.algos is None:
            self.algos = self.get_algos_and_performance()
            for init_algo in self.algos:
                self.seed_algos.append(init_algo)
            self.run_numeric_refinement(
                self.seed_algos,
                variants_per_parent=self.calm_args.numeric_refine_initial_variants,
                top_k=0,
                parent_limit=len(self.seed_algos),
                source_label='INITIAL_NUMERIC_REFINE',
            )

        max_stuck_threshold = self.calm_args.max_steps // 20 if self.calm_args.max_stuck_threshold < 0 else self.calm_args.max_stuck_threshold
        if self.rs.random() < self.calm_args.speed_collapse * self.age_stuck or self.age_stuck >= max_stuck_threshold:
            self.log_info(f"\n Collapse after stucking for {self.age_stuck} rounds \n")
            self.age_stuck = 0
            if len(self.algos) > 0:
                self.used_prompts = []
                best_algo = self.algos[np.argmax([a.perf for a in self.algos])]
                self.log_info(f"During collapse, the best algo with perf {best_algo.perf} has been kept")
                self.algos = [best_algo]
                for seed_algo in self.seed_algos:
                    if seed_algo not in self.algos:
                        self.algos.append(seed_algo)

        sorted_indices = np.argsort([a.perf for a in self.algos])[::-1]
        self.algos = [self.algos[i] for i in sorted_indices]

        algos_head = self.algos[:self.population_size]

        curr_used_prompts = []

        # ---------------------------------------------------------------------------- #
        #                                Prepare dataset                               #
        # ---------------------------------------------------------------------------- #
        ub_simplification = self.calm_args.ub_simplification
        ub_injection = self.calm_args.ub_injection
        ub_replacement = self.calm_args.ub_replacement
        ub_crossover = self.calm_args.ub_crossover

        n_ops = np.zeros(4, dtype=int)
        p_ops = np.array([ub_simplification, ub_injection, ub_replacement, ub_crossover]).astype(float)
        if len(self.algos) < 2:
            p_ops[-1] = 0
        if len(self.algos) < self.population_size and ub_injection > 0:
            p_ops[1] = np.max(p_ops) + 1
        if np.sum(p_ops) <= 0:
            p_ops[:] = 1
            if len(self.algos) < 2:
                p_ops[-1] = 0
        p_ops /= np.sum(p_ops)
        sample_res = self.rs.choice(4, size=self.n_prompts, p=p_ops, replace=True)
        for i_op in sample_res:
            n_ops[i_op] += 1
        ub_simplification, ub_injection, ub_replacement, ub_crossover = n_ops
        self.log_info(f'UB of OPs: simplification - {ub_simplification}, injection - {ub_injection}, replacement - {ub_replacement}, crossover - {ub_crossover}')
        
        rank = 1 + np.arange(len(algos_head))
        p = 1 / rank
        p /= np.sum(p)
        # ------------------ Simplification, Injection, Replacement ----------------- #
        if len(algos_head) > 0:
            for upper_bound, prompt_template in zip([ub_simplification, ub_injection, ub_replacement], [self.prompt_simplification, self.prompt_injection, self.prompt_replacement]):
                n_new_prompts = 0
                n_trial = 0
                while n_trial <= 1000 and n_new_prompts < upper_bound:
                    n_trial += 1
                    indices = [self.rs.choice(len(algos_head), p=p)]
                    algos_for_prompt = [algos_head[i] for i in indices]
                    prompt = Prompt(prompt_template(algos_for_prompt))
                    if prompt not in self.used_prompts:
                        self.used_prompts.append(prompt)
                    if prompt not in curr_used_prompts:
                        curr_used_prompts.append(prompt)
                    elif not self.calm_args.allow_duplicate_prompts:
                        continue
                    dataset_dict['prompt'].append([
                        {'role': 'system', 'content': self.system_prompt},
                        {'role': 'user', 'content': prompt.prompt}
                    ])
                    n_new_prompts += 1

            # --------------------------------- Crossover -------------------------------- #
            n_trial = 0
            n_new_crossover = 0
            while len(self.algos) >= 2 and n_trial < 1000 and n_new_crossover < ub_crossover:
                n_trial += 1
                algo_0_idx = self.rs.choice(len(algos_head), p=p)
                algo_0 = algos_head[algo_0_idx]
                algo_1_idx = None
                log_msg = None
                if self.rs.random() <= .5:
                    # Performance-based
                    algo_1_idx = self.rs.choice(len(algos_head), p=p)
                    if algo_0 == algos_head[algo_1_idx]:
                        continue
                    log_msg = f"Crossover driven by performance: {algo_0.sid} (Rank {rank[algo_0_idx]}) x {self.algos[algo_1_idx].sid} (Rank {rank[algo_1_idx]})"
                else:
                    # Diversity-based
                    distances = [- idea_distance(base_idea=algo_0.idea, new_idea=algo_1.idea) for algo_1 in self.algos]
                    distance_rank = np.argsort(np.argsort(distances)) + 1
                    distance_based_p = 1 / distance_rank
                    distance_based_p /= np.sum(distance_based_p)
                    algo_1_idx = self.rs.choice(len(self.algos), p=distance_based_p)
                    if distances[algo_1_idx] == 0:
                        continue
                    log_msg = f"Crossover driven by diversity: {algo_0.sid} (Rank {rank[algo_0_idx]}) x {self.algos[algo_1_idx].sid}, Distance: {distances[algo_1_idx]}"
                prompt = Prompt(self.prompt_crossover([algo_0, self.algos[algo_1_idx]]))
                if prompt not in self.used_prompts:
                    self.used_prompts.append(prompt)
                if prompt not in curr_used_prompts:
                    curr_used_prompts.append(prompt)
                elif not self.calm_args.allow_duplicate_prompts:
                    continue
                dataset_dict['prompt'].append([
                    {'role': 'system', 'content': self.system_prompt},
                    {'role': 'user', 'content': prompt.prompt}
                ])
                self.log_info(log_msg)
                n_new_crossover += 1

            # ---------------------------------- Revisit --------------------------------- #
            self.last_revisited_prompts = []
            candidate_prompts = [
                prompt for prompt in self.used_prompts
                if prompt.n_calls > 0
                and not prompt.is_creation
                and prompt not in curr_used_prompts
                and prompt.age(self.train_epoch) >= self.calm_args.revisit_gap
                and prompt.feasible_algo_generated
            ]
            n_revisits = min(self.calm_args.ub_revisit, len(candidate_prompts))
            if n_revisits > 0:
                prompt_perfs = np.array([prompt.best_generated_algo_perf for prompt in candidate_prompts])
                prompt_rank = 1 + np.argsort(np.argsort(-prompt_perfs))
                prompt_p = 1 / prompt_rank
                prompt_p = prompt_p / np.sum(prompt_p)
                revisit_indices = self.rs.choice(len(candidate_prompts), size=n_revisits, p=prompt_p, replace=False)
                for revisit_idx in revisit_indices:
                    revisit_prompt = candidate_prompts[revisit_idx]
                    self.last_revisited_prompts.append(revisit_prompt)
                    self.log_info(f"Revisiting {revisit_prompt.op} prompt with {revisit_prompt.status_str}")
                    dataset_dict['prompt'].append([
                        {'role': 'system', 'content': self.system_prompt},
                        {'role': 'user', 'content': revisit_prompt.prompt}
                    ])


            # --------------------------------- Creation --------------------------------- #
            if len(dataset_dict['prompt']) == 0:
                self.log_info('No prompts have been added, add creation')
                prompt = self.prompt_creation
                dataset_dict['prompt'].append([
                    {'role': 'system', 'content': self.system_prompt},
                    {'role': 'user', 'content': self.prompt_creation}
                ])
                if prompt not in self.used_prompts:
                    self.used_prompts.append(Prompt(prompt))

        self.train_dataset = Dataset.from_dict(dataset_dict)
        self.messages = dataset_dict['prompt']
        self.log_info(f'Prepared {len(self.messages)} prompts')
        self.train_epoch += 1

    def query_all(self):
        """
        Sequentially send each prompt in self.train_dataset to the LLM via self.client,
        then run self.reward_func on each reply.

        Returns:
            contents: List[str]         — the raw assistant replies
            rewards_list: List[List]    — the reward_func outputs (one list per prompt)
        """
        all_messages    = [entry['prompt'] for entry in self.train_dataset]
        all_contents    = []

        # 1) Query LLM for each prompt
        for messages in all_messages:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
            all_contents.append(resp.choices[0].message.content)

        # 2) Wrap into the shape reward_func expects
        completions_batch = [[{'content': c}] for c in all_contents]

        # 3) Call reward_func once on the whole batch
        rewards = self.reward_func(all_messages, completions_batch)

        return all_contents, rewards

    def query_local_model(self):
        assert self.local_generation_only, 'Local query path should only be used for no-GRPO local baselines.'
        assert self.tokenizer is not None, 'Tokenizer is required for local generation.'
        from unsloth import FastLanguageModel

        FastLanguageModel.for_inference(self.model)
        device = next(self.model.parameters()).device
        all_messages = []
        completions_batch = []
        temperature = max(1e-5, float(self.calm_args.generation_temperature))
        top_p = float(self.calm_args.generation_top_p)
        pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None and self.tokenizer.pad_token_id is not None:
            pad_token_id = self.tokenizer.pad_token_id

        with torch.inference_mode():
            for messages in self.messages:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = self.tokenizer(prompt_text, return_tensors="pt")
                inputs = {key: value.to(device) for key, value in inputs.items()}
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1000,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=self.calm_args.n_generations,
                    pad_token_id=pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
                prompt_len = inputs["input_ids"].shape[1]
                decoded = self.tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
                for content in decoded:
                    all_messages.append(messages)
                    completions_batch.append([{'content': content}])

        rewards = self.reward_func(all_messages, completions_batch)
        return [completion[0]['content'] for completion in completions_batch], rewards
    
    def reward_func(self, prompts, completions, **kwargs):
        self.log_step += 1
        if len(self.algos) >= self.population_size:
            self.age_stuck += 1
            self.log_info(f'Stuck counter += 1, arrives at {self.age_stuck}')
        self.log_info(f"=== Step {self.log_step} (Epoch {self.train_epoch}) ===")
        res = []
        mean_perfs = []
        average_idea_word_count = []
        curr_algos = []
        curr_prompts = []
        curr_responses = []
        curr_algos_reward_idx = []
        numeric_refine_parents = []
        for curr_algo_i, (prompt, completion) in enumerate(zip(prompts, completions)):
            prompt = prompt[-1]['content']
            prompt_idx = self.used_prompts.index(prompt)
            prompt = self.used_prompts[prompt_idx]
            curr_prompts.append(prompt)
            is_revisit = prompt in self.last_revisited_prompts
            algo_name = f"{prompt.op}{'_rev' if is_revisit else ''}({self.log_step})"
            
            response = completion[0]['content']
            curr_responses.append(response)
            idea = extract_first_double_braced(response)
            if idea is None:
                idea = extract_idea_description(response)
            idea_start = 'The idea of the algorithm is to'
            if idea is None or not idea.startswith(idea_start) or len(idea) - len(idea_start) <= 10:
                res.append(self.calm_args.reward_idea_not_exist)
                prompt.record_trial({'performance': 'idea_not_exist', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue

            code = get_code(response)
            if code is None:
                # Reward for not enclosing the code in a Python block
                res.append(self.calm_args.reward_code_not_exist)
                prompt.record_trial({'performance': 'code_not_exist', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue

            step_func = extract_function_from_string(code)
            if step_func is None:
                # Reward for no function found
                res.append(self.calm_args.reward_function_not_exist)
                prompt.record_trial({'performance': 'function_not_exist', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue
            if not self.matches_expected_signature(step_func):
                res.append(self.calm_args.reward_function_not_exist)
                prompt.record_trial({'performance': 'signature_mismatch', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue
            code_key = self.code_signature(code)
            if code_key in self.seen_code_signatures:
                res.append(self.calm_args.reward_random_algorithm)
                prompt.record_trial({'performance': 'duplicate_code', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                self.log_info(f"{prompt.op.upper()}{'_REV' if is_revisit else ''} | Rejected exact duplicate implementation before evaluation")
                continue
            
            algo = HeuristicPolicy(step_func, name=algo_name, problem_name=self.problem_name)
            algo.code = code
            algo.code_key = code_key
            algo.idea = idea
            algo.name = algo_name
            algo.birth = self.log_step
            algo.response = response
            algo.parent_prompt_type = prompt.op
            algo.born_from_revisit = is_revisit
            res.append(None)
            curr_algos.append(algo)
            curr_algos_reward_idx.append(curr_algo_i)

        remaining_evaluations = self.calm_args.evaluation_budget - self.evaluations_used
        if remaining_evaluations < len(curr_algos):
            overflow_algos = curr_algos[max(remaining_evaluations, 0):]
            overflow_indices = curr_algos_reward_idx[max(remaining_evaluations, 0):]
            for algo, curr_algo_i in zip(overflow_algos, overflow_indices):
                prompt = curr_prompts[curr_algo_i]
                prompt.record_trial({'performance': 'budget_exhausted', 'n_epoch': self.train_epoch, 'is_revisit': getattr(algo, 'born_from_revisit', False)})
                res[curr_algo_i] = self.calm_args.reward_random_algorithm
            curr_algos = curr_algos[:max(remaining_evaluations, 0)]
            curr_algos_reward_idx = curr_algos_reward_idx[:max(remaining_evaluations, 0)]

        self.evaluations_used += len(curr_algos)
        curr_algo_running_results = ray.get([evaluate_code.remote(algo, self.instances) for algo in curr_algos])
        for algo, curr_algo_i, running_res in zip(curr_algos, curr_algos_reward_idx, curr_algo_running_results):
            code = algo.code
            prompt = curr_prompts[curr_algo_i]
            is_revisit = getattr(algo, 'born_from_revisit', False)
            if isinstance(running_res, str):
                # Running error
                res[curr_algo_i] = self.calm_args.reward_bug_in_function
                prompt.record_trial({'performance': 'code_bug', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue
            perfs = np.array(running_res['performance'])
            perf = np.mean(perfs)
            if 'random' in code or 'np.random' in code:
                res[curr_algo_i] = self.calm_args.reward_random_algorithm
                prompt.record_trial({'performance': 'random_algorithm', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                continue
            algo.perf = perf
            algo.perfs = perfs.copy()
            self.seen_code_signatures.add(algo.code_key)
            if self.is_seen_performance_profile(perfs):
                res[curr_algo_i] = self.calm_args.reward_random_algorithm
                prompt.record_trial({'performance': 'duplicate_performance_profile', 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
                self.log_info(f"{prompt.op.upper()}{'_REV' if is_revisit else ''} | Rejected duplicate performance profile after evaluation | Perf: {perf:.6f} | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
                continue
            self.record_performance_profile(perfs)
            numeric_refine_parents.append(algo)

            base_algos = []
            for base_code in prompt.base_codes:
                for a in self.algos:
                    if a.code.strip() == base_code.strip():
                        base_algos.append(a)
                        break

            is_new = algo not in self.algos
            is_new_best = perf > self.best_perf
            if is_new:
                self.algos.append(algo)
            if len(base_algos) == 0:
                base_algos = self.seed_algos[:]
            best_base_perf = np.max([a.perf for a in base_algos])
            is_better = perf > best_base_perf
            prompt.record_trial({'performance': float(perf), 'n_epoch': self.train_epoch, 'is_revisit': is_revisit})
            self.log_info(f"{prompt.op.upper()}{'_REV' if is_revisit else ''} | Based on: [{', '.join([a.sid for a in base_algos])}] | Perf: {perf:.6f} | New Best: {is_new_best} | Better than parents: {is_better} | Evals: {self.evaluations_used}/{self.calm_args.evaluation_budget}")
            if is_new_best:
                self.age_stuck = 0
                self.log_info(f"New best performance: {perf} at step {self.log_step} by {algo_name}")
                self.log_info(f"Idea: {algo.idea}")
                os.makedirs(path.join(self.save_dir, 'algos'), exist_ok=True)
                with open(path.join(self.save_dir, 'algos', f"S{self.log_step}_{algo.sid}.py"), 'w+') as fp:
                    fp.write(code)

            reward = None

            average_idea_word_count.append(len(algo.idea.split()))

            if prompt.op == 'initialization':
                reward = 0.0
            else:
                delta_perf = np.clip(abs(perf - best_base_perf) / max(min(abs(perf), abs(best_base_perf)), 1e-10), 1e-10, 1.0)
                if is_better:
                    best_base_algo = max(base_algos, key=lambda a: a.perf)
                    profile_stats = self.profile_reward_stats(algo, best_base_algo)
                    if self.passes_profile_reward_gate(profile_stats):
                        reward = 1.0 + delta_perf + self.profile_reward_bonus(algo, best_base_algo, stats=profile_stats)
                    else:
                        reward = 0.0
                        if profile_stats is not None:
                            self.log_info(
                                "PROFILE_GATE_SKIP | "
                                f"Based on: [{best_base_algo.sid}] | Perf: {perf:.6f} | "
                                f"Mean delta: {profile_stats['mean_delta']:.6f} | "
                                f"Worst delta: {profile_stats['worst_delta']:.6f} | "
                                f"Non-worse frac: {profile_stats['non_worse_fraction']:.2f}"
                            )
                else:
                    if perf >= best_base_perf:
                        reward = 0.0
                    else:
                        reward = self.calm_args.reward_random_algorithm / 2 * (delta_perf if algo not in base_algos else (2*.8))
                if prompt.is_injection:
                    # Injected component
                    match = re.search(r"The new component ([A-Za-z()'\- ]+?) has been introduced", curr_responses[curr_algo_i])
                    if match:
                        new_component = match.group(1).strip()
                        if new_component not in self.injected_components and is_new:
                            self.injected_components.append(new_component)
                            self.log_info(f'New component {new_component} has been introduced')

            assert reward is not None
            res[curr_algo_i] = reward

            mean_perfs.append(perf)

        self.run_numeric_refinement(numeric_refine_parents)

        perfs = map(str, sorted([a.perf for a in self.algos])[::-1])
        self.log_info(f"Number of algos: {len(self.algos)}, Perfs: {','.join(perfs)}")

        return res
    
    @property
    def system_prompt(self):
        return f"""\
            Searching superior heuristics on the {self.problem.name} problem in an evolutionary manner through conversation between User and Assistant. In this problem, {self.problem.description} The User provides existing algorithms and requests a new one.\n\n{self.prompt_algo_requirements()}"""
    
    @property
    def prompt_creation(self):
        assert self.algorithm_template is not None, 'No template was provided while prompting for creation'
        return f"""Be very creative and inventive. Generate an efficient algorithm following the template below:\n\n{self.algorithm_template}{self.prompt_design_strategy()}"""

    def prompt_design_strategy(self):
        strategies = [
            "Keep the strongest working data flow intact and refine one to three expressions that determine the final priorities.",
            "Add one deterministic context modifier derived from the current inputs, then combine it with an existing priority expression.",
            "Prefer small algebraic edits, smooth transformations, or dimensionless normalizers over a complete rewrite.",
            "Preserve the parent algorithm's output shape, vectorization style, and validity conventions while changing its scoring logic.",
            "When two candidates are otherwise similar, introduce a deterministic secondary signal from information already available to the function.",
            "Use at most two new derived quantities, and make each one interact with an existing term instead of replacing the whole rule.",
            "Remove or soften brittle constants by deriving their scale from the current inputs or from aggregate statistics already present.",
        ]
        strategy = strategies[self.rs.choice(len(strategies))]
        return f"\n\n## General Search Strategy\n{strategy}"

    def prompt_local_refinement_guidance(self):
        return dedent("""\
            ## Local Refinement Guidance
            Preserve the parent implementation's main structure and make a small, coherent edit rather than replacing the algorithm wholesale.
            Change only the minimal code region needed to express the new idea.
            The returned function must use the exact template function name and signature.\
        """)
    
    def prompt_simplification(self, algos):
        return f"""Please create a locally refined version of the following algorithm. Keep the working structure, remove unnecessary complexity, and improve the expressions that produce the final priorities.\n\n{self.prompt_algo_details(algos)}{self.prompt_design_strategy()}\n\n{self.prompt_local_refinement_guidance()}"""
    
    def prompt_injection(self, algos):
        prompt = f"""Inject one novel, meaningful component into the following algorithm while preserving its main data flow. The component may be self-devised or inspired by ideas from other domains or problems, but it should modify or scale an existing priority expression rather than replace the whole algorithm.\n\n{self.prompt_algo_details(algos)}{self.prompt_design_strategy()}\n\n{self.prompt_local_refinement_guidance()}\n\nUse a concise noun phrase to describe the new component in the responded idea like "The new component ... has been introduced."."""
        if len(self.injected_components) > 0:
            prompt += f""" Exclude the following components that have already been explored: {', '.join(self.injected_components[-10:])}."""
        return prompt
    
    def prompt_replacement(self, algos):
        _MODE_SPECS = [
            ('a fixed, instance-independent decision rule', 'an instance-dependent rule that derives its value from the current observation'),
            ('a key hyper-parameter expressed as either a constant literal or a stationary variable', 'a more principled constant justified by theory or practice'),
            ('a fragment that assigns equal or near-equal credits to multiple elements', 'a fragment where credits are deterministically and reasonably differentiated')
        ]
        p1, p2 = _MODE_SPECS[self.rs.choice(len(_MODE_SPECS))]
        prompt = f"""For the following algorithm, identify {p1} and rewrite it to {p2}. Preserve the surrounding implementation and make the smallest coherent code change that expresses the replacement.\n\n{self.prompt_algo_details(algos)}{self.prompt_design_strategy()}\n\n{self.prompt_local_refinement_guidance()}"""
        return prompt

    def prompt_algo_details(self, algos):
        algo_detail = ""
        if len(algos) == 0:
            return ""
        sort_indices = np.argsort([a.perf for a in algos])[::-1]
        algos = [algos[i] for i in sort_indices]
        
        for i, algo in enumerate(algos):
            score_profile = self.prompt_score_profile(algo)
            algo_detail += f"""## Algorithm {i+1}\n* Performance: {algo.perf_str} {self.problem.unit} (Rank: {i + 1})\n* Score profile: {score_profile}\n* Idea: {algo.idea}\n* Code:```python\n{algo.code}```\n\n"""
            algo.last_used_epoch = self.train_epoch
        return algo_detail.strip()

    def prompt_score_profile(self, algo):
        if algo.perfs is None:
            return "not available"
        perfs = np.ravel(algo.perfs).astype(float)
        if len(perfs) == 0:
            return "not available"
        summary = (
            f"mean={np.mean(perfs):.6f}, std={np.std(perfs):.6f}, "
            f"best={np.max(perfs):.6f}, worst={np.min(perfs):.6f}, n={len(perfs)}"
        )
        if len(perfs) <= 8:
            sample = perfs
        else:
            sample_indices = np.linspace(0, len(perfs) - 1, num=8, dtype=int)
            sample = perfs[sample_indices]
        sample_str = ", ".join(f"{x:.6f}" for x in sample)
        return f"{summary}; representative_scores=[{sample_str}]"
    
    def prompt_algo_requirements(self):
        return dedent("""\
            ## Your Task
            You should first present a concise conceptual description, followed by a complete code implementation.
            
            * The description must:
                * Be enclosed with a double brace and starts with "The idea of the algorithm is to".
                * Ensure it is self-contained, insightful, and creatively original.
                * Not reference or rely on any prior ideas or existing code.
            * The code must:
                * Use exactly the same function name, argument names, argument order, and type annotations shown in the provided template.
                * Not add, remove, rename, or reorder function arguments.
                * Strictly follow the input-output variable names and types used in the provided implementation.
                * Be a single Python function formatted within Python code blocks.
                * Exclude any usage examples.
                * Ensure the algorithm is deterministic.
                * Avoid introducing unnecessary, arbitrarily-tuned hyperparameters; any parameters used should be essential and systematically derived from the input.
                * When parent code is provided, prefer a minimal local refinement that preserves its working structure unless the prompt explicitly asks for a broader recombination.
                      
            Overall, your response should be like:
            {{The idea of the algorithm is to (sepcific description here)}}
            ```python
            your code here
            ```
            Except for the idea and code, do not give additional explanations or comments.\
        """)
    
    def prompt_crossover(self, algos):
        return f"""Please generate a new algorithm that is motivated by the following algorithms but performs better on any same instance. Preserve the stronger working structure where possible and transfer at most one clear component from the other algorithm.\n{self.prompt_algo_details(algos)}{self.prompt_design_strategy()}\n\n{self.prompt_local_refinement_guidance()}
        """
    
    def get_algos_and_performance(self):
        res = []
        
        seed_algo_fp = self.calm_args.seed_algo_fp
        if seed_algo_fp == '':
            seed_algo_fp = path.join(cfp, 'configs', self.problem_name, 'seed.py')
        else:
            seed_algo_fp = path.join(cfp, seed_algo_fp)
        if path.exists(seed_algo_fp):
            algo_name = 'seed'
            algo = HeuristicPolicy(step_func=seed_algo_fp, name=algo_name, problem_name=self.problem_name)
            perfs = algo.run_one_episode_sync(instances=self.instances)['performance']
            idea = open(seed_algo_fp, 'r').readlines()[0][1:].strip()
            if not idea.startswith('The idea of the algorithm is to'):
                idea = f'The idea of the algorithm is to solve the {self.problem_name} in some way'
            algo.perf = np.mean(perfs)
            algo.perfs = perfs.copy()
            algo.idea = idea
            algo.code = open(seed_algo_fp, 'r').read()
            self.seen_code_signatures.add(self.code_signature(algo.code))
            self.record_performance_profile(perfs)
            res.append(algo)
        return res
    
