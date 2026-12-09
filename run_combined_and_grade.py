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
from llms import LLMRequestError, LLMTimeoutError, call_cloud_model
from prompts import combined_hnmr_cnmr_strict_prompt

######################################## parameter area ########################################

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

parser = argparse.ArgumentParser(
    description="Run benchmark by feeding matched 1H NMR and 13C NMR data for the same molecule ID."
)
parser.add_argument('--dataset_path', type=str, default='./datasets')
parser.add_argument('--answer_path', type=str, default='./answers')
parser.add_argument('--result_path', type=str, default='./results')
parser.add_argument('--difficulty', type=str, choices=['easy', 'medium', 'hard'], required=True)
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
parser.add_argument(
    '--request_timeout_seconds',
    type=int,
    default=1800,
    help='maximum wall-clock seconds to wait for one model attempt before scoring it as a timeout error',
)
parser.add_argument('--limit', type=int, default=None, help='only run the first N matched samples')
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
parser.add_argument(
    '--dry_run',
    action='store_true',
    help='build matched prompts and write no results; useful for checking ID alignment without model calls',
)
parser.add_argument(
    '--stop_on_account_overdue',
    action='store_true',
    help='stop immediately after an API account-overdue error is recorded',
)

args = parser.parse_args()
logging.info("Combined experiment configuration:")
logging.info('\n' + tabulate(vars(args).items(), headers=['Parameter', 'Value'], tablefmt='grid'))


class CombinedExperimentRunner:
    def __init__(self) -> None:
        self.hnmr_file = Path(f"{args.dataset_path}/hnmr/{args.difficulty}.json")
        self.cnmr_file = Path(f"{args.dataset_path}/cnmr/{args.difficulty}.json")
        self.answer_file = Path(f"{args.answer_path}/{args.difficulty}.csv")

        limit_suffix = f"_limit{args.limit}" if args.limit else ""
        extra_suffix = f"_{args.result_suffix}" if args.result_suffix else ""
        model_name_safe = args.model_name.replace('/', '-').replace('\\', '-')
        self.result_file = Path(
            f"{args.result_path}/combine/{args.difficulty}/{model_name_safe}/"
            f"{'with_formula' if args.with_formula else 'without_formula'}{limit_suffix}{extra_suffix}.csv"
        )
        self.result_file.parent.mkdir(parents=True, exist_ok=True)
        logging.info(f"HNMR data file: {self.hnmr_file}")
        logging.info(f"CNMR data file: {self.cnmr_file}")
        logging.info(f"Result will be stored at: {self.result_file}")

    def is_account_overdue_error(self, error: Exception) -> bool:
        error_text = str(error).lower()
        return (
            "accountoverdueerror" in error_text
            or "overdue balance" in error_text
            or "insufficient_balance" in error_text
            or "insufficient balance" in error_text
        )

    def load_matched_samples(self, answers) -> list[tuple[str, dict, dict]]:
        hnmr_molecules = json_extractor(self.hnmr_file)
        cnmr_molecules = json_extractor(self.cnmr_file)
        if hnmr_molecules is None or cnmr_molecules is None:
            raise ValueError("Failed to load HNMR or CNMR data.")

        hnmr_by_id = {str(molecule['nmr_challenge_id']).strip(): molecule for molecule in hnmr_molecules}
        cnmr_by_id = {str(molecule['nmr_challenge_id']).strip(): molecule for molecule in cnmr_molecules}
        answer_ids = [str(value).strip() for value in answers['NMR_Challenge_ID'].dropna().tolist()]
        selected_ids = load_selected_ids(args.only_ids_file)

        common_ids = set(hnmr_by_id).intersection(cnmr_by_id)
        missing_hnmr = sorted(set(cnmr_by_id) - set(hnmr_by_id))
        missing_cnmr = sorted(set(hnmr_by_id) - set(cnmr_by_id))
        if missing_hnmr:
            logging.warning(f"{len(missing_hnmr)} CNMR IDs do not have matching HNMR data.")
        if missing_cnmr:
            logging.warning(f"{len(missing_cnmr)} HNMR IDs do not have matching CNMR data.")

        matched: list[tuple[str, dict, dict]] = []
        for sample_id in answer_ids:
            if sample_id not in common_ids:
                continue
            if selected_ids is not None and sample_id not in selected_ids:
                continue
            matched.append((sample_id, hnmr_by_id[sample_id], cnmr_by_id[sample_id]))

        if args.limit is not None:
            matched = matched[:args.limit]

        logging.info(
            f"Matched {len(matched)} samples by nmr_challenge_id "
            f"(HNMR={len(hnmr_by_id)}, CNMR={len(cnmr_by_id)}, common={len(common_ids)})."
        )
        return matched

    def run(self) -> None:
        answers = pd.read_csv(self.answer_file, encoding='utf-8')
        matched_samples = self.load_matched_samples(answers)

        if args.dry_run:
            logging.info("Dry run enabled; showing one prompt preview and exiting before model calls.")
            if matched_samples:
                sample_id, hnmr_molecule, cnmr_molecule = matched_samples[0]
                hnmr_payload = token_formater(hnmr_molecule, args.with_formula)
                cnmr_payload = token_formater(cnmr_molecule, args.with_formula)
                formula = hnmr_molecule.get('formula') if args.with_formula else None
                prompt_text = combined_hnmr_cnmr_strict_prompt(hnmr_payload, cnmr_payload, formula)
                logging.info(f"First matched sample ID={sample_id}")
                logging.info(f"Prompt preview:\n{prompt_text[:3000]}")
            return

        results = []
        for index, (sample_id, hnmr_molecule, cnmr_molecule) in enumerate(matched_samples, start=1):
            logging.info("=" * 10 + f"{args.difficulty}-{index}-[ID]-{sample_id}" + "=" * 10)

            filtered = answers.loc[answers['NMR_Challenge_ID'].astype(str) == sample_id]
            if filtered.empty:
                logging.error(f"No answer entry for ID {sample_id}, skipping.")
                continue
            answer = filtered.iloc[0]

            hnmr_payload = token_formater(hnmr_molecule, args.with_formula)
            cnmr_payload = token_formater(cnmr_molecule, args.with_formula)
            hnmr_formula = hnmr_molecule.get('formula', '')
            cnmr_formula = cnmr_molecule.get('formula', '')
            if hnmr_formula and cnmr_formula and hnmr_formula != cnmr_formula:
                logging.warning(
                    f"Formula mismatch for ID={sample_id}: HNMR={hnmr_formula}, CNMR={cnmr_formula}"
                )
            formula = hnmr_formula if args.with_formula else None
            prompt_text = combined_hnmr_cnmr_strict_prompt(hnmr_payload, cnmr_payload, formula)

            model_prediction_chn_name = ''
            model_prediction_eng_name = ''
            model_prediction_smile = ''
            model_response = ''
            return_flag = False
            last_error = None
            parse_status = 'not_attempted'
            error_type = ''
            stop_after_sample = False

            for try_idx in range(1, args.max_try_times + 1):
                logging.info(f"Attempt {try_idx}/{args.max_try_times} for sample ID={sample_id}")
                try:
                    model_response = call_cloud_model(
                        prompt=prompt_text,
                        model_series=args.model_series,
                        model_name=args.model_name,
                        temperature=args.temperature,
                        request_timeout_seconds=args.request_timeout_seconds,
                    )
                    last_error = None
                except LLMTimeoutError as exc:
                    last_error = exc
                    logging.error(f"Model request timed out for sample ID={sample_id}: {exc}")
                    error_type = 'timeout_failure'
                    parse_status = 'timeout_failed'
                    break
                except LLMRequestError as exc:
                    last_error = exc
                    logging.error(f"Model request failed for sample ID={sample_id}: {exc}")
                    if args.stop_on_account_overdue and self.is_account_overdue_error(exc):
                        logging.error(
                            "Account-overdue error detected; stopping this run immediately "
                            "after persisting the current failure."
                        )
                        error_type = 'request_failure'
                        parse_status = 'request_failed'
                        stop_after_sample = True
                        break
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
                ) = extract_answer(model_response, prefer_last=True)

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
                        "Formula": hnmr_formula,
                        "Answer": answer['True names'],
                        "Smile": answer['SMILES'],
                        "Prediction-chn": model_prediction_chn_name,
                        "Prediction-eng": model_prediction_eng_name,
                        "Smile-LLM": model_prediction_smile,
                        "Similarity": 0.0,
                        "Correct": 0 if error_type == 'timeout_failure' else '',
                        "NameMatch": 0,
                        "SmilesMatch": 0,
                        "TanimotoPass": 0,
                        "ParseStatus": parse_status,
                        "ErrorType": error_type,
                        "ScoredInDenominator": 1 if error_type == 'timeout_failure' else (0 if error_type == 'request_failure' else 1),
                        "HNMRPeakCount": len(hnmr_molecule.get('peaks', [])),
                        "CNMRPeakCount": len(cnmr_molecule.get('peaks', [])),
                        "Response": model_response,
                    }
                )
                persist_results(self.result_file, results)
                if stop_after_sample:
                    return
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
                    "Formula": hnmr_formula,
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
                    "HNMRPeakCount": len(hnmr_molecule.get('peaks', [])),
                    "CNMRPeakCount": len(cnmr_molecule.get('peaks', [])),
                    "Response": model_response,
                }
            )
            persist_results(self.result_file, results)


def main() -> None:
    runner = CombinedExperimentRunner()
    runner.run()


if __name__ == "__main__":
    main()
