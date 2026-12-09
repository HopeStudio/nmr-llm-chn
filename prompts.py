system_prompt = """
You are an expert in organic structure elucidation from NMR data.
Use the provided molecular formula and processed NMR signals to infer the single best matching structure.

Output discipline:
- Follow the requested output format exactly.
- If analysis is requested, keep it concise and evidence-based.
- If only a final answer block is requested, output only that block.
- The final structure must include:
  - Chinese compound name
  - English compound name
  - a valid SMILES string
"""


def base_prompt(nmr_data, formula=None):
    return f"""
1. Here is a molecule's NMR data{"" if formula is None else f", and its molecular formula is {formula}"}.
2. The processed NMR data is:
```
{nmr_data}
```

Please identify the compound and return its Chinese name, English name, and SMILES string.

Return only in this format:
### ANSWER START ###
'Chinese_name':...;'English_name':...;'Structure':...
### ANSWER END ###
"""


def cnmr_easy_prompt(nmr_data, formula=None):
    return f"""
1. This is a 13C NMR structure identification task{"" if formula is None else f", and the molecular formula is {formula}"}.
2. The processed 13C NMR data is:
```
{nmr_data}
```

Please identify the most likely structure using 13C NMR reasoning.

Focus on:
- the number of distinct carbon environments
- the likely carbon types implied by the chemical shifts
- symmetry suggested by repeated or limited unique carbon signals
- whether the formula and total carbon count match the candidate structure

Useful 13C NMR heuristics:
- 160-220 ppm often indicates carbonyl carbons
- 100-160 ppm often indicates aromatic or alkene carbons attached to hetero atoms
- 50-90 ppm often indicates carbons attached to O, N, or halogens
- 0-50 ppm often indicates simple alkyl carbons

Important:
- This is not a 1H NMR task.
- Do not rely on proton splitting logic.
- Treat class and J values as weak hints only.
- Prefer simple, common structures when the evidence supports them.
- Avoid overcomplicated aromatic ester guesses unless the shifts strongly support them.

Return only in this format:
### ANSWER START ###
'Chinese_name':...;'English_name':...;'Structure':...
### ANSWER END ###
"""


def cnmr_medium_prompt(nmr_data, formula=None):
    return f"""
1. This is a medium-difficulty 13C NMR structure identification task{"" if formula is None else f", and the molecular formula is {formula}"}.
2. The processed 13C NMR data is:
```
{nmr_data}
```

Please identify the single most likely structure using disciplined 13C NMR reasoning.

Use this decision process internally before choosing a structure:
1. Compute the degree of unsaturation from the formula and reject any candidate that exceeds it.
2. Count the number of distinct carbon signals and treat that count as a hard constraint unless symmetry clearly explains fewer signals.
3. Assign each signal to a likely carbon type before thinking of named molecules.
4. Prefer the simplest structure that explains all carbons, all hetero atoms, and the formula.
5. Do not add rings, fused rings, or extra substituents unless the formula and signal count clearly require them.

Important anti-error rules:
- This is a 13C task, not a 1H task.
- Treat hydrogens, class, integral, and J values only as weak auxiliary hints.
- Do not guess aromatic esters, aromatic ketones, quinolines, naphthalenes, or other overbuilt scaffolds unless the formula and signal pattern strongly force them.
- If the formula has too few unsaturations for an aromatic ring, do not output an aromatic structure.
- If there are only 2 to 4 distinct carbon signals, strongly consider a highly symmetric simple structure before considering complex frameworks.
- For aromatic proposals, the number of unique aromatic carbons must match the substitution pattern and symmetry.
- If two candidates are similar, choose the one with fewer structural assumptions.

Useful 13C heuristics:
- 190-220 ppm usually means aldehyde or ketone carbonyl, not ester or acid.
- 165-185 ppm usually means ester, acid, amide, carbonate, or anhydride-type carbonyl.
- Around 155-165 ppm with methoxy signals can indicate anisole-like aryl-O carbons rather than a carbonyl.
- 50-60 ppm is often methoxy or heteroatom-substituted sp3 carbon.
- 60-70 ppm plus a signal near 14 ppm strongly suggests an ethoxy group.
- Around 20 ppm often suggests aryl methyl; around 10-15 ppm often suggests simple alkyl methyl.
- A signal near 90-110 ppm in oxygen-rich formulas may indicate acetal-like carbons.
- When the formula is acyclic and oxygen-rich, first consider esters, acids, anhydrides, ethers, acetals, and simple aliphatic chains before aromatic structures.

Targeted error-avoidance rules for this benchmark:
- Distinguish biphenyl-type systems from naphthalene-type fused rings:
  if the formula and signal count can be explained by two phenyl rings linked by a single bond, prefer biphenyl before naphthalene.
- Distinguish ring substitution patterns carefully:
  para-disubstituted benzene often gives 4 aromatic carbon environments;
  1,2,4,5-substitution can collapse to 3 aromatic carbon environments;
  monosubstituted benzene usually gives 4 aromatic carbon environments.
- Do not convert simple benzyl or phenoxy side chains into aryl esters or aryl ketones unless a true ester/ketone carbonyl is clearly present.
- If the formula contains O2 and one carbonyl, check whether the second oxygen is in an ether or alcohol rather than assuming an ester attached directly to the ring.
- If the formula contains O3 or O4 and the spectrum has only 2 to 4 unique signals, strongly favor symmetric aliphatic diesters, anhydrides, acetals, or trialkoxy/trimethoxy patterns.
- For methoxy-rich aromatic compounds:
  three equivalent methoxy groups plus a highly symmetric aromatic pattern can indicate 1,3,5-trisubstitution.
- For nitrogen-containing formulas:
  first place the nitrogen count in the simplest possible way.
  With one nitrogen and no carbonyl, prefer amine or nitrile before fused N-heteroaromatics unless the unsaturation clearly requires a heteroaromatic ring.
  With one nitrogen and one carbonyl, consider amide before ring-embedded aza systems.
- For sulfur-containing formulas with multiple oxygens:
  do not assume sulfone or sulfonic acid unless the formula and oxidation state strongly require it.
  Also consider thioether-linked dicarboxylic acids or other low-complexity sulfur skeletons.
- For purely hydrocarbon formulas with low DBE:
  prefer acyclic diene/alkene candidates over cycloalkenes if the signal count fits an open-chain symmetric structure better.

Sanity checks:
- Verify the total carbon count matches the candidate.
- Verify each oxygen or nitrogen in the formula has a plausible place in the structure.
- Verify the candidate explains why some carbons are equivalent.
- Reject candidates that introduce unsupported carbonyl types or aromatic substitution patterns.

Return only in this exact format:
### ANSWER START ###
'Chinese_name':...;'English_name':...;'Structure':...
### ANSWER END ###
"""


def combined_hnmr_cnmr_strict_prompt(hnmr_data, cnmr_data, formula=None):
    return f"""
You are an expert in organic structure elucidation using combined 1H NMR and 13C NMR evidence.

The following 1H NMR and 13C NMR data are from the same unknown molecule.
Your goal is to determine one single best structure.

Molecular formula:
{formula if formula is not None else "Not provided"}

Processed 1H NMR data:
```
{hnmr_data}
```

Processed 13C NMR data:
```
{cnmr_data}
```

Use the following decision process internally:

Step 1. Formula check
- If the molecular formula is provided, calculate the likely degree of unsaturation.
- Reject structures that clearly violate the formula, carbon count, heteroatom count, or unsaturation.

Step 2. 13C NMR skeleton check
- Count the number of distinct 13C signals.
- Infer likely carbon types from chemical shifts:
  - 190-220 ppm: aldehyde or ketone carbonyl
  - 165-185 ppm: ester, acid, amide, carbonate, anhydride-type carbonyl
  - 100-160 ppm: aromatic or alkene carbons, often affected by heteroatoms
  - 50-90 ppm: carbons attached to O, N, halogens, or acetal-like carbons
  - 0-50 ppm: alkyl carbons
- Use the signal count to infer symmetry and reject candidates with impossible carbon equivalence patterns.

Step 3. 1H NMR fragment check
- Use integrals, multiplicities, and chemical shifts to infer likely proton fragments.
- Check for common patterns such as methyl, ethyl, methoxy, aldehyde proton, aromatic substitution patterns, alkene protons, alcohol/acid protons, and heteroatom-adjacent protons.
- Do not rely on 1H data alone if the 13C signal count contradicts the candidate.

Step 4. Cross-spectrum consistency
- The final candidate must explain both spectra at the same time.
- A proposed aromatic substitution pattern must fit both aromatic proton patterns and aromatic carbon signal count.
- A proposed carbonyl type must fit both 13C carbonyl shift and any 1H evidence.
- A proposed alkyl/alkoxy fragment must fit both proton splitting/integral and carbon shifts.
- If the spectra suggest symmetry, prefer a symmetric structure over an unnecessarily complex asymmetric one.

Step 5. Final choice
- Choose the simplest chemically reasonable structure that satisfies the formula and both NMR spectra.
- Avoid hallucinated large scaffolds, fused aromatic rings, extra substituents, or unsupported functional groups.
- If multiple candidates remain, choose the one with the fewest unsupported assumptions.

Output requirements:
- Give exactly one compound.
- The Chinese name, English name, and SMILES must refer to the same structure.
- The SMILES must be valid.
- Do not output explanations, tables, markdown, or alternative candidates.
- Do not include any text outside the answer block.

Return only in this exact format:
### ANSWER START ###
'Chinese_name':...;'English_name':...;'Structure':...
### ANSWER END ###
"""
