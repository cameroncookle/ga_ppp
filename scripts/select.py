#!/usr/bin/env python3

import sys
import pandas as pd
import torch
import yaml
import time
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import AllChem, DataStructs, MACCSkeys, rdMolDescriptors

import numpy as np
import os

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import Descriptors
import os
import sys
from rdkit.Chem import RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer



ml_df_path = '/z/projects/antibiotics/scintillators/ppp_cis/run_4/cache.csv'
save_dir = '/z/projects/antibiotics/scintillators/ppp_cis/run_4/min_max_dir/'

smiles_col = 'smiles'
device = 'cuda:0'


allowed_elements = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}

allowed_atom_filter = True
radical_filter = True
charge_filter = True
atom_filter = True

n_atoms = 27
max_sa_score = 4.0
max_scaffolds = 30_000
n_pick = 1_000

s1_ub = 1.0
t1_lb = 0.35

def has_radicals(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())

def net_charge(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.GetFormalCharge(mol)

def has_unallowed_elements(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return any(a.GetAtomicNum() not in allowed_elements for a in mol.GetAtoms())




def filter(all_hits):

    if allowed_atom_filter:
        pre_unallowed = len(all_hits)
        smiles_out = all_hits['smiles'].tolist()
        unallowed_els = [has_unallowed_elements(x) for x in smiles_out]
        all_hits['unallowed_els'] = unallowed_els
        all_hits = all_hits[all_hits['unallowed_els'] == False].reset_index(drop=True)
        print(f'unallowed atom filter before and after: {pre_unallowed} / {len(all_hits)}')


    if radical_filter:
        pre_radical = len(all_hits)
        smiles_out = all_hits['smiles'].tolist()
        radical_count = [has_radicals(x) for x in smiles_out]
        all_hits['radicals'] = radical_count
        all_hits = all_hits[all_hits['radicals'] == False].reset_index(drop=True)  
        print(f'radical filter before and after: {pre_radical} / {len(all_hits)}')


    if charge_filter:
        pre_charge = len(all_hits)
        smiles_out = all_hits['smiles'].tolist()
        charge_count = [net_charge(x) for x in smiles_out]
        all_hits['charge'] = charge_count
        all_hits = all_hits[all_hits['charge'] == 0].reset_index(drop=True)  
        print(f'charge filter before and after: {pre_charge} / {len(all_hits)}')

    if atom_filter:
        pre_atom_count = len(all_hits)
        smiles_out = all_hits['smiles'].tolist()
        mols_out = [Chem.MolFromSmiles(x) for x in smiles_out]
        atoms_out = [x.GetNumHeavyAtoms() for x in mols_out]
        all_hits['atom_count'] = atoms_out   
        all_hits = all_hits[all_hits['atom_count'] < n_atoms].reset_index(drop=True)
        print(f'atom filter before and after: {pre_atom_count} / {len(all_hits)}')


    return all_hits


def ring_skeleton(mol):
    ###Determines the skeleton -> murcko scaffold -> convert all bonds to single and all atoms to carbon
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    generic = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(generic)


def smiles_to_morgan(smiles_list, radius=3, n_bits=2048):
    fps = []
    counter = 0
    
    for s in smiles_list:
        try:
            mol = Chem.MolFromSmiles(s)

            if mol is None:
                arr = np.zeros((n_bits,), dtype=int)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                arr = np.zeros((n_bits,), dtype=int)
                DataStructs.ConvertToNumpyArray(fp, arr)
        except:
            arr = np.zeros((n_bits,), dtype=int)

        fps.append(arr)
        counter += 1


    return torch.tensor(np.array(fps))

def compute_all_tanimoto(a, b):

    batch_size = 512
    num_batches = (len(a) + batch_size - 1) // batch_size
    tan_sims = []
    t_ = time.time()

    for batch in range(num_batches):

        start_idx = (batch) * batch_size
        stop_idx = (batch+1) * batch_size

        a_ = a[start_idx:stop_idx]



        intersection = a_ @ b.T
        a_sum = a_.sum(dim=1, keepdim=True)
        b_sum = b.sum(dim=1, keepdim=True).T
        union = a_sum + b_sum - intersection
        tanimoto_sim = intersection / union.clamp_min(1e-6)

        tan_sims.append(tanimoto_sim)


    return torch.cat((tan_sims))


def main():

    os.makedirs(save_dir, exist_ok=True)

    ###1. Load and clean
    df = pd.read_csv(ml_df_path)
    print(f'Molecule step 0: {len(df)}')
    df = df.dropna(subset=["smiles", "de_s1", "de_t1", "f1", "fitness"])
    df = df.drop_duplicates("smiles").reset_index(drop=True)
    print(f'Molecules after step 1: {len(df)}')

    ###2. drop strange property molecules
    artefact = ((df['de_s1'] - df['de_t1']).abs() < 0.01) & (df['f1'] < 1e-4) & (df['conv'] == False)
    df = df[~artefact].reset_index(drop=True)
    print(f'Molecules after step 2: {len(df)}')

    ###3. Pick mols with low S1 and not too low T1
    df = df[(df["de_s1"] < s1_ub) & (df["de_t1"] >= t1_lb)]
    print(f'Molecules after step 3: {len(df)}')

    ###4. Filter
    df = filter(df)
    print(f'Molecules after step 4: {len(df)}')

    ###5. Sort by fitness and then kill off non-novel scaffolds
    df = df.sort_values("fitness").reset_index(drop=True)

    kept_rows = []
    skeletons_seen = set()

    for row in df.itertuples():

        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            continue

        # 5a. ring skeleton: skip if we already kept a (better) molecule with it
        try:
            skeleton = ring_skeleton(mol)
        except Exception:
            continue
        if skeleton in skeletons_seen:
            continue

        # 5c. makeability.  If this one fails, the skeleton is NOT marked as seen,
        #     so a lower-ranked molecule with the same skeleton can still be kept.
        sa = sascorer.calculateScore(mol)
        if sa > max_sa_score:
            continue

        skeletons_seen.add(skeleton)
        kept_rows.append(row)

        if len(kept_rows) >= max_scaffolds:
            break



    ###6. Min max pick
    candidates = pd.DataFrame(kept_rows)
    print(f'Molecules after step 5: {len(candidates)}')

    smiles_candidates = candidates[smiles_col].tolist()
    morgan_candidates = smiles_to_morgan(smiles_candidates).to(torch.float16).to(device)
    tan_matrix = compute_all_tanimoto(morgan_candidates, morgan_candidates)

    n = min(n_pick, len(candidates))
    selected = [0]
    closest = tan_matrix[0].clone()
    closest[0] = 2.0

    for _ in range(n - 1):

        nxt = int(closest.argmin())
        selected.append(nxt)
        closest = torch.maximum(closest, tan_matrix[nxt])
        closest[nxt] = 2.0

    ###7. save
    final_df = candidates.iloc[selected]
    final_df.to_csv(f'{save_dir}/min_max.csv', index=False)











if __name__ == '__main__':
    try:
        main()
    except AttributeError:
        _, error_message, _ = sys.exc_info()
        print(error_message)
