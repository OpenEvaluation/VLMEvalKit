import os
import os.path as osp
import pandas as pd
from collections import defaultdict

from .gen_base import GenBaseTextDataset
from vlmeval.smp import load, dump, track_progress_rich, parse_json, get_intermediate_file_path
from vlmeval.dataset.utils.judge_util import build_judge  # your existing judge builder


prompt_for_eval = """
You are a strict factual evaluator.

Your task:
Inspect the infographic image (provided separately) and answer the binary factual question below.

Rules:
- Answer **1** ONLY if the requirement is clearly satisfied in the image.
- Answer **0** if the requirement is NOT satisfied, unclear, ambiguous, partially met, or cannot be confirmed.
- No partial credit. Ambiguity = 0.
- Base your judgment ONLY on visible evidence in the infographic.
- Even if the image is empty, blank, corrupted, unreadable, or clearly incorrect, you MUST still output a valid JSON object following the required format. In such cases, the answer should be 0.

-------------------------------------
FACTUAL QUESTION:
{question}
-------------------------------------

**Output Format (JSON ONLY)**:
```json
{{
  "analysis": "<your reasoning based strictly on what is visible>",
  "answer": "<0 or 1>"
}}
```
The response must contain only valid JSON.
"""  # noqa: E501


def legal_response_struct(item):
    if not isinstance(item, dict):
        return False
    return 'answer' in item and str(item['answer']) in ['0', '1']


class IGenBench(GenBaseTextDataset):
    """GenExam dataset wrapper for image generation and scoring."""

    TYPE = 'T2I'
    NUM_GENERATIONS = 1
    DEFAULT_JUDGE = 'g0ts58lpy268529ba4'  # gemini-2.5-flash

    DATASET_URL = {
        'IGenBench': '/mlx_devbox/users/chenguanhong/playground/vlmevalkit/data/igenbench.tsv'
    }

    DATASET_MD5 = {
        'IGenBench': '34f7651d443e8a027b627fc9e29ba4f9',
    }

    def build_prompt(self, line):
        """Build a text-only prompt list for JanusGeneration.generate_inner."""
        if isinstance(line, int):
            line = self.data.iloc[line]
        prompt_text = line['prompt']
        messages = []
        messages.append(dict(type='text', value=prompt_text))
        return messages

    @classmethod
    def evaluate_sample(cls, judge_model, sample):
        if isinstance(sample, pd.Series):
            sample = sample.to_dict()

        img = cls.extract_single_image_from_response(sample['prediction'])

        if img is None:
            return dict(results=[])

        try:
            scoring_points = eval(sample['answer'])
        except Exception:
            return dict(results=[])

        results = []
        for scoring_point in scoring_points:
            question = scoring_point['question']
            q_type = scoring_point.get('question_type', 'Unknown')
            score_prompt = prompt_for_eval.format(question=question)

            score_messages = [
                {'type': 'image', 'value': img},
                {'type': 'text', 'value': score_prompt},
            ]

            retry = 3
            score = {}
            while retry > 0:
                try:
                    resp = judge_model.generate(message=score_messages)
                    score = parse_json(resp)
                    if legal_response_struct(score):
                        break
                except Exception:
                    pass
                retry -= 1

            if legal_response_struct(score):
                res = {
                    'question': question,
                    'question_type': q_type,
                    'analysis': score.get('analysis', ''),
                    'answer': int(score['answer']),
                    'is_valid': True
                }
            else:
                res = {
                    'question': question,
                    'question_type': q_type,
                    'analysis': 'Parsing failed',
                    'answer': -1,
                    'is_valid': False
                }
            results.append(res)
        return dict(results=results)

    def evaluate(self, eval_file, **judge_kwargs):
        """Score generated images."""
        judge = judge_kwargs['model']
        nproc = judge_kwargs.pop('nproc', 16)
        _ = judge_kwargs.pop('verbose', None)
        _ = judge_kwargs.pop('retry', None)

        tmp_file = get_intermediate_file_path(eval_file, f'_{judge}_tmp', 'pkl')
        score_file = get_intermediate_file_path(eval_file, f'_{judge}', 'tsv')
        rating_file = get_intermediate_file_path(eval_file, f'_{judge}_rating', 'json')

        judge_kwargs['temperature'] = 1
        judge_kwargs['reasoning_effort'] = 'low'
        judge_kwargs['max_tokens'] = 16384
        judge_kwargs['timeout'] = 600
        model = build_judge(**judge_kwargs)

        eval_df = load(eval_file)
        eval_df['index'] = eval_df['index'].astype(str)

        if not osp.exists(score_file):
            res = {}
            if osp.exists(tmp_file):
                res = load(tmp_file)

            todo_mask = ~eval_df['index'].isin(res.keys())
            data_un = eval_df[todo_mask].reset_index(drop=True)

            if len(data_un) > 0:
                samples = [data_un.iloc[i] for i in range(len(data_un))]
                indices = [x['index'] for x in samples]
                jobs = [dict(judge_model=model, sample=sample) for sample in samples]
                track_progress_rich(
                    self.evaluate_sample,
                    jobs,
                    keys=indices,
                    save=tmp_file,
                    nproc=nproc,
                )

            score_map = load(tmp_file) if osp.exists(tmp_file) else {}

            def get_results(idx):
                if idx in score_map:
                    return score_map[idx]['results']
                return []

            eval_df['score_results'] = [get_results(idx) for idx in eval_df['index']]
            dump(eval_df, score_file)

        if osp.exists(tmp_file):
            os.remove(tmp_file)

        results = load(score_file)
        rating = self.calculate_score(results)
        dump(rating, rating_file)
        return rating

    def calculate_score(self, eval_results):
        all_items = []
        for _, row in eval_results.iterrows():
            res_list = row['score_results']
            if isinstance(res_list, str):
                try:
                    res_list = eval(res_list)
                except Exception:
                    res_list = []

            if not isinstance(res_list, list):
                continue

            for item in res_list:
                if item.get('is_valid', False):
                    all_items.append(item)

        if not all_items:
            return {'error': 'No valid results'}

        df = pd.DataFrame(all_items)

        summary = {}
        print('=' * 80)
        print('Score Report:')

        # Overall
        overall_acc = df['answer'].mean()
        summary['Overall'] = overall_acc
        print(f'Overall Score: {overall_acc:.4f}')

        # By Type
        print('-' * 40)
        print('By Question Type:')
        type_groups = df.groupby('question_type')
        for q_type, group in type_groups:
            acc = group['answer'].mean()
            summary[q_type] = acc
            print(f'{q_type}: {acc:.4f} ({len(group)} questions)')
        print('=' * 80)

        return summary
