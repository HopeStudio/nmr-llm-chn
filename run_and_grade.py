######################################## import area ########################################

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from helper import (
    calculate_tanimoto,
    clean_model_response,
    extract_answer,
    json_extractor,
    load_selected_ids,
    persist_results,
    token_formater,
    verdict_calculation,
)
from llms import LLMRequestError, call_cloud_model
from prompts import (
    base_prompt,
    cnmr_easy_prompt,
    cnmr_medium_prompt,
)

######################################## parameter area ########################################

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_path', type=str, default='./datasets')
parser.add_argument('--answer_path', type=str, default='./answers')
parser.add_argument('--result_path', type=str, default='./results')
parser.add_argument('--difficulty', type=str, choices=['easy', 'medium', 'hard'], required=True)
parser.add_argument('--nmr', type=str, choices=['hnmr', 'cnmr', 'both'], required=True)
parser.add_argument(
    '--model_series',
    type=str,
    required=True,
    help='provider channel: deepseek/bigmodel/qwen/aliyun-coding/xiaomi/doubao/kimi/tencent/minimax',
)
parser.add_argument('--model_name', type=str, required=True, help='model id sent to the provider')
parser.add_argument('--temperature', type=float, choices=[0.0, 0.5, 0.8, 1.0], default=0.0, help='sampling temperature')
parser.add_argument('--with_formula', action='store_true')
parser.add_argument('--max_try_times', type=int, default=5)
parser.add_argument('--limit', type=int, default=None, help='only run the first N samples')
parser.add_argument(
    '--only_ids_file',
    type=str,
    default=None,
    help='optional text/csv file containing one benchmark ID per line (or an Id column) to rerun a subset',
)
parser.add_argument(
    '--result_suffix',
    type=str,
    default='',
    help='optional suffix appended to the result filename before the .csv extension',
)

args = parser.parse_args()
logging.info("Experiment configuration:")
logging.info('\n' + tabulate(vars(args).items(), headers=['Parameter', 'Value'], tablefmt='grid'))


class ExperimentRunner:
    def __init__(self, nmr_type: str):
        self.nmr_type = nmr_type

        self.json_file = Path(f"{args.dataset_path}/{self.nmr_type}/{args.difficulty}.json")

        self.answer_file = Path(f"{args.answer_path}/{args.difficulty}.csv")
        limit_suffix = f"_limit{args.limit}" if args.limit else ""
        extra_suffix = f"_{args.result_suffix}" if args.result_suffix else ""
        model_name_safe = args.model_name.replace('/', '-').replace('\\', '-')

        # 提示词随谱种/难度固定：碳谱 probe 题用专用模板，其余用通用 base 模板
        if self.nmr_type == 'cnmr' and args.difficulty == 'easy':
            self.prompt = cnmr_easy_prompt
        elif self.nmr_type == 'cnmr' and args.difficulty == 'medium':
            self.prompt = cnmr_medium_prompt
        else:
            self.prompt = base_prompt

        self.result_file = Path(
            f"{args.result_path}/{self.nmr_type}/{args.difficulty}/{model_name_safe}/"
            f"{'with_formula' if args.with_formula else 'without_formula'}{limit_suffix}{extra_suffix}.csv"
        )
        self.result_file.parent.mkdir(parents=True, exist_ok=True)
        logging.info(f"Result will be stored at: {self.result_file}")

    def run(self) -> None:
        answers = pd.read_csv(self.answer_file, encoding='utf-8')
        molecules = json_extractor(self.json_file)
        selected_ids = load_selected_ids(args.only_ids_file)
        if selected_ids is not None:
            molecules = [
                molecule for molecule in molecules
                if str(molecule['nmr_challenge_id']).strip() in selected_ids
            ]
            logging.info(f"Subset rerun enabled: {len(molecules)} samples remain after ID filtering.")
        results = []

        for index, molecule in enumerate(molecules, start=1):
            if args.limit and index > args.limit:
                break

            sample_id = molecule['nmr_challenge_id']
            logging.info("=" * 10 + f"{args.difficulty}-{index}-[ID]-{sample_id}" + "=" * 10)

            filtered = answers.loc[answers['NMR_Challenge_ID'] == sample_id]
            if filtered.empty:
                logging.error(f"No answer entry for ID {sample_id}, skipping.")
                continue
            answer = filtered.iloc[0]

            prompt_payload = token_formater(molecule, args.with_formula)
            prompt_text = self.prompt(prompt_payload, molecule['formula'] if args.with_formula else None)

            model_prediction_chn_name = ''
            model_prediction_eng_name = ''
            model_prediction_smile = ''
            model_response = ''
            return_flag = False
            last_error = None
            parse_status = 'not_attempted'
            error_type = ''

            for try_idx in range(1, args.max_try_times + 1):
                logging.info(f"Attempt {try_idx}/{args.max_try_times} for sample ID={sample_id}")
                try:
                    model_response = call_cloud_model(
                        prompt=prompt_text,
                        model_series=args.model_series,
                        model_name=args.model_name,
                        temperature=args.temperature,
                    )
                    last_error = None
                except LLMRequestError as exc:
                    last_error = exc
                    logging.error(f"Model request failed for sample ID={sample_id}: {exc}")
                    if try_idx == args.max_try_times:
                        error_type = 'request_failure'
                        parse_status = 'request_failed'
                        break
                    time.sleep(5 + try_idx)
                    continue
                except Exception as exc:
                    last_error = exc
                    logging.exception(f"Unexpected model error for sample ID={sample_id}: {exc}")
                    if try_idx == args.max_try_times:
                        error_type = 'request_failure'
                        parse_status = 'request_failed'
                        break
                    time.sleep(5 + try_idx)
                    continue

                model_response = clean_model_response(model_response)
                (
                    model_prediction_chn_name,
                    model_prediction_eng_name,
                    model_prediction_smile,
                    return_flag,
                    parse_status,
                ) = extract_answer(model_response)

                logging.info(f"Prediction CN: {model_prediction_chn_name}")
                logging.info(f"Prediction EN: {model_prediction_eng_name}")
                logging.info(f"Prediction SMILES: {model_prediction_smile}")

                if return_flag:
                    break

            if not return_flag:
                if not error_type:
                    error_type = 'parse_failure'
                logging.warning(
                    f"Sample ID={sample_id} could not be scored normally. "
                    f"parse_status={parse_status}, error_type={error_type}, last_error={last_error}"
                )
                results.append(
                    {
                        "Id": sample_id,
                        "Formula": molecule["formula"],
                        "Answer": answer['True names'],
                        "Smile": answer['SMILES'],
                        "Prediction-chn": model_prediction_chn_name,
                        "Prediction-eng": model_prediction_eng_name,
                        "Smile-LLM": model_prediction_smile,
                        "Similarity": 0.0,
                        "Correct": '',
                        "NameMatch": 0,
                        "SmilesMatch": 0,
                        "TanimotoPass": 0,
                        "ParseStatus": parse_status,
                        "ErrorType": error_type,
                        "ScoredInDenominator": 0 if error_type == 'request_failure' else 1,
                        "Response": model_response,
                    }
                )
                persist_results(self.result_file, results)
                continue

            correct_smiles = answer['SMILES']
            tanimoto_similarity = calculate_tanimoto(correct_smiles, model_prediction_smile)
            verity, name_match, smiles_match, tanimoto_pass = verdict_calculation(
                answer['True names'],
                model_prediction_chn_name,
                model_prediction_eng_name,
                correct_smiles,
                model_prediction_smile,
                tanimoto_similarity,
            )

            if verity == 1:
                error_type = ''
            elif name_match == 1 and smiles_match == 0:
                error_type = 'correct_name_wrong_smiles'
            elif smiles_match == 1 and name_match == 0:
                error_type = 'correct_smiles_wrong_name'
            elif model_prediction_smile:
                error_type = 'wrong_answer'
            else:
                error_type = 'invalid_or_missing_structure'

            results.append(
                {
                    "Id": sample_id,
                    "Formula": molecule["formula"],
                    "Answer": answer['True names'],
                    "Smile": answer['SMILES'],
                    "Prediction-chn": model_prediction_chn_name,
                    "Prediction-eng": model_prediction_eng_name,
                    "Smile-LLM": model_prediction_smile,
                    "Similarity": tanimoto_similarity,
                    "Correct": verity,
                    "NameMatch": name_match,
                    "SmilesMatch": smiles_match,
                    "TanimotoPass": tanimoto_pass,
                    "ParseStatus": parse_status,
                    "ErrorType": error_type,
                    "ScoredInDenominator": 1,
                    "Response": model_response,
                }
            )
            persist_results(self.result_file, results)


def main() -> None:
    nmr_targets = ['hnmr', 'cnmr'] if args.nmr == 'both' else [args.nmr]
    for nmr_type in nmr_targets:
        logging.info(f"Starting benchmark for nmr={nmr_type}")
        experiment = ExperimentRunner(nmr_type)
        experiment.run()


if __name__ == "__main__":
    main()
