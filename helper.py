import csv
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import DataStructs, rdFingerprintGenerator

# Morgan 指纹生成器的默认参数固定，提到模块级复用，避免每次判分都重新构造
_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator()

# 模型回答的两种合法包裹格式：英文模板与中文模板
_ANSWER_BLOCK_PATTERNS = [
	r"###\s*ANSWER START\s*###\s*(.*?)\s*###\s*ANSWER END\s*###",
	r"###\s*回答区域开始\s*###\s*(.*?)\s*###\s*回答区域结束\s*###",
]

# 从回答块里抠字段；中文字段名只在模型自行翻译模板时出现，保留为兜底别名
_FIELD_PATTERNS = {
	"chn": [
		r"['\"]?(?:Chinese_name|Chinese name|中文名)['\"]?\s*[:：]\s*['\"]?(.+?)['\"]?(?=\s*;|$|\n)",
	],
	"eng": [
		r"['\"]?(?:English_name|English name|英文名)['\"]?\s*[:：]\s*['\"]?(.+?)['\"]?(?=\s*;|$|\n)",
	],
	"smiles": [
		r"['\"]?(?:Structure|SMILES|Smile|结构)['\"]?\s*[:：]\s*['\"]?(.+?)['\"]?(?=\s*;|$|\n)",
	],
}


def json_extractor(filename):
	try:
		with open(filename, "r", encoding="utf-8") as file:
			txt = file.read()
		json_data = json.loads(txt)
		return json_data
	except Exception as e:
		print("[ERROR]\n", str(e))


def token_formater(data, with_formula):
	"""
		json structure of single molecule
		{
			'formula': 'C4H8O2', 
			'nmr_challenge_id': 129, 
			'peaks': [
				{'name': 'A (s)', 'shift': 2.07, 'range': [2.08, 2.05], 'hydrogens': 3, 'integral': 1.463, 'class': 's', 'j_values': []}, 
				{'name': 'B (q)', 'shift': 4.14, 'range': [4.17, 4.11], 'hydrogens': 2, 'integral': 1.0, 'class': 'q', 'j_values': [7.14, 7.14, 7.14]}, 
				{'name': 'C (t)', 'shift': 1.28, 'range': [1.3, 1.26], 'hydrogens': 3, 'integral': 1.473, 'class': 't', 'j_values': [7.16, 7.16]}
			]
		}
	"""
	try:
		peaks = []
		for peak in data["peaks"]:
			peak_str = "--------\n"
			peak_str += f"Name: {peak['name']}\n"
			peak_str += f"Shift: {peak['shift']}\n"
			peak_str += f"Range: {' '.join(str(value) for value in peak['range'])}\n"
			if with_formula:  # Only include hydrogens if formula is included
				peak_str += f"Hydrogens: {peak['hydrogens']}\n"
			peak_str += f"Integral: {peak['integral']}\n"
			peak_str += f"Class: {peak['class']}\n"
			peak_str += f"J values: {' '.join(str(value) for value in peak['j_values'])}\n"
			
			if 'method' in peak:
				peak_str += f"Method: {peak['method']}\n"
				
			peaks.append(peak_str)
		
		if with_formula:
			formatted_data = f"\nFormula: {data.get('formula', 'N/A')}\nPeaks:\n{''.join(peaks)}"
		else:
			formatted_data = f"\nPeaks:\n{''.join(peaks)}"

		return formatted_data
		
	except Exception as e:
		logging.error(f"Error formatting data: {str(e)}")
		return ""


def calculate_tanimoto(smile1, smile2):
	"""用 RDKit Morgan 指纹计算两个 SMILES 的 Tanimoto 相似度，非法 SMILES 返回 0"""
	try:
		mol1 = Chem.MolFromSmiles(str(smile1), sanitize=True)
		mol2 = Chem.MolFromSmiles(str(smile2), sanitize=True)
		
		if mol1 is None or mol2 is None:
			print(f"[ERROR-1] Invalid SMILES: '{smile1}' or '{smile2}'")
			return 0

		fp1 = _MORGAN_GENERATOR.GetFingerprint(mol1)
		fp2 = _MORGAN_GENERATOR.GetFingerprint(mol2)
		return DataStructs.TanimotoSimilarity(fp1, fp2)
	
	except Exception as e:
		print(f"[ERROR-0] Tanimoto coefficient calculation failed: {e}")
		return 0


def canonical_smiles_match(smiles1, smiles2):
	"""比较两个 SMILES 规范化后的字符串是否指同一分子"""
	if not smiles1 or not smiles2:
		return False
	
	try:
		mol1 = Chem.MolFromSmiles(str(smiles1), sanitize=True)
		mol2 = Chem.MolFromSmiles(str(smiles2), sanitize=True)

		if mol1 is None or mol2 is None:
			return False
		
		can1 = Chem.MolToSmiles(mol1, canonical=True, isomericSmiles=True)
		can2 = Chem.MolToSmiles(mol2, canonical=True, isomericSmiles=True)
		
		return can1 == can2
		
	except Exception as e:
		print(f"Error comparing canonical SMILES: {e}")
		return False


def normalize_name(text: str) -> str:
	"""名称归一化：NFKC、小写、去掉空白与标点，用于名称匹配"""
	if not text:
		return ""
	normalized = unicodedata.normalize("NFKC", str(text)).strip().lower()
	normalized = re.sub(r"[\s\-_,;:(){}\[\]\"'`]+", "", normalized)
	return normalized


def names_match(truth_name: str, pred_chn_name: str, pred_eng_name: str) -> bool:
	"""标准答案名称与模型给出的中文名/英文名任一归一化后完全相等即算命中"""
	truth = normalize_name(truth_name)
	if not truth:
		return False
	candidates = {
		normalize_name(pred_chn_name),
		normalize_name(pred_eng_name),
	}
	candidates.discard("")
	return truth in candidates


def verdict_calculation(
	truth_name: str,
	pred_chn_name: str,
	pred_eng_name: str,
	smiles_correct: str,
	smiles_llm: str,
	tanimoto: float,
) -> Tuple[int, int, int, int]:
	"""判对口径：名称匹配 / 规范化 SMILES 匹配 / Tanimoto>0.99，三者取或"""
	name_match = 1 if names_match(truth_name, pred_chn_name, pred_eng_name) else 0
	smiles_match = 1 if canonical_smiles_match(smiles_correct, smiles_llm) else 0
	tanimoto_pass = 1 if tanimoto > 0.99 else 0
	verdict = 1 if (name_match or smiles_match or tanimoto_pass) else 0
	return verdict, name_match, smiles_match, tanimoto_pass


def _strip_value(value: Optional[str]) -> str:
	"""去掉字段值两端空白与成对引号"""
	if value is None:
		return ''
	return value.strip().strip('"').strip("'").strip()


def _extract_fields(block: str) -> Tuple[str, str, str]:
	"""从一个回答块里抽出中文名、英文名、结构式三个字段"""
	extracted = {}
	for key, candidates in _FIELD_PATTERNS.items():
		extracted[key] = ''
		for pattern in candidates:
			hit = re.search(pattern, block, re.IGNORECASE | re.DOTALL)
			if hit:
				extracted[key] = _strip_value(hit.group(1))
				break
	return extracted["chn"], extracted["eng"], extracted["smiles"]


def extract_answer(text: str, prefer_last: bool = False) -> Tuple[str, str, str, bool, str]:
	"""
	从模型回答里抽取 (中文名, 英文名, 结构式, 是否成功, 解析状态)。

	prefer_last=False：单谱行为，每个模板只取第一个回答块；
	prefer_last=True：联合谱行为，推理模型可能在思考中先复述模板，故取最后一个可用块。
	两种策略在历史数据上并不等价（6191 条响应里有 10 条结果不同），因此保留开关。
	"""
	if not text:
		logging.error("Model response is empty.")
		return '', '', '', False, 'empty_response'

	if prefer_last:
		for pattern in _ANSWER_BLOCK_PATTERNS:
			matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
			for block in reversed(matches):
				chn_name, eng_name, structure = _extract_fields(block.strip())
				if chn_name or eng_name or structure:
					return chn_name, eng_name, structure, True, 'strict_block'
	else:
		for pattern in _ANSWER_BLOCK_PATTERNS:
			match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
			if match:
				chn_name, eng_name, structure = _extract_fields(match.group(1).strip())
				if chn_name or eng_name or structure:
					return chn_name, eng_name, structure, True, 'strict_block'

	# 兜底：模型没有严格照模板输出时，仍从全文里捞字段
	chn_name, eng_name, structure = _extract_fields(text)
	if chn_name or eng_name or structure:
		return chn_name, eng_name, structure, True, 'loose_recovery'

	logging.error("Failed to extract answer block from model response.")
	logging.error(text)
	return '', '', '', False, 'parse_failure'


def clean_model_response(response: str) -> str:
	"""清掉模型输出里的 HTML 标签、特殊 token，并把连续空白压成一个空格"""
	if not response:
		return ""
	cleaned = response
	cleaned = re.sub(r'<[^>]+>', '', cleaned)
	cleaned = re.sub(r'\s+', ' ', cleaned)
	for token in ['<|endoftext|>', '<|startoftext|>', '<pad>', '<unk>', '<s>', '</s>']:
		cleaned = cleaned.replace(token, '')
	return cleaned.strip()


def persist_results(result_file: Path, results: list[dict]) -> None:
	"""每次拿到一条结果就整表回写，保证中途中断也能留下已完成的部分"""
	pd.DataFrame(results).to_csv(result_file, index=False, quoting=csv.QUOTE_ALL)


def load_selected_ids(only_ids_file: Optional[str]) -> Optional[set[str]]:
	"""读取 --only_ids_file 指定的 ID 子集；未指定时返回 None 表示全量"""
	if not only_ids_file:
		return None

	selected_ids: set[str] = set()
	ids_path = Path(only_ids_file)
	if not ids_path.exists():
		raise FileNotFoundError(f"ID selection file not found: {ids_path}")

	if ids_path.suffix.lower() == '.csv':
		frame = pd.read_csv(ids_path)
		candidate_columns = ['Id', 'ID', 'id', 'NMR_Challenge_ID']
		id_column = next((col for col in candidate_columns if col in frame.columns), None)
		if id_column is None:
			raise ValueError(f"No ID column found in selection CSV: {ids_path}")
		selected_ids = {
			str(value).strip()
			for value in frame[id_column].dropna().tolist()
			if str(value).strip()
		}
	else:
		for raw_line in ids_path.read_text(encoding='utf-8').splitlines():
			value = raw_line.strip()
			if value and not value.startswith('#'):
				selected_ids.add(value)

	logging.info(f"Loaded {len(selected_ids)} selected IDs from {ids_path}")
	return selected_ids
