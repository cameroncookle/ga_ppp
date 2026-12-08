#!/usr/bin/env python3
import os
import random
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
import selfies as sf

import torch
import sys
import PPP_CIS
import sanity_filter
from rdkit import Chem


torch.set_num_threads(1)

## GA params
delete_mult = 1.0
add_mult = 1.5

n_start = 5_000
n_cull = 1_000
n_children = 5_000
n_generations = 80

## Property params
# stageA settings: no hard brightness cut, no S1 gate, no T1 target
s1_ub = 1.15
s1_lb = 0.1
t1_lb = 0.3
bright_w = 0.3

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
random.seed(SEED)

##seed list
seed_list = ["c1ccccc1", "c1ccc2ccccc2c1", "c1ccc2c(c1)ccc1ccccc12", "c1ccc2cccc-2cc1", "c1ccsc1",
            "c1cc[nH]c1", "c1ccoc1", "c1ccncc1", "O=C1C=CC(=O)C=C1", "B1C=CC=C1",
            "C=CC=CC=C", "C=CC=CC=CC=C", "CN=CC=NC"]
             

##directories
out_dir = '/z/projects/antibiotics/scintillators/ppp_cis/run_4/'
cache_file = 'cache.csv'


_SUBST = ["N", "O", "C#N", "C=O", "CN(C)", "S"]
SINGLE = Chem.BondType.SINGLE
DOUBLE = Chem.BondType.DOUBLE


from rdkit.Chem.Scaffolds import MurckoScaffold

def smiles_to_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold))

def cell(smiles):
    #Creates the MAP-Elites cell. A cell is defined by the number of rings, Nitrogen, Boron, Oxygen and sulphur + conjugated size
    mol = Chem.MolFromSmiles(smiles)
    el = [a.GetSymbol() for a in mol.GetAtoms()]
    n_pi = sum(a.GetIsAromatic() or a.GetHybridization() == Chem.HybridizationType.SP2 for a in mol.GetAtoms())
    return (min(mol.GetRingInfo().NumRings(), 6), min(el.count("N"), 4), min(el.count("B"), 2),
            min(el.count("O") + el.count("S"), 3), min(n_pi // 6, 5))


def _free_valence(a):
    #Checks the total number of Hydrognes

    a.UpdatePropertyCache(strict=False)
    return a.GetTotalNumHs()
 
 
def _new_atom(el):
    #Creates a new atom on the rdkit mols

    at = Chem.Atom(el)
    at.SetNoImplicit(False)
    return at
 
 
def m_swap(m):
    #Swaps a specific atom out in the molecule

    a = random.choice(list(m.GetAtoms()))
    a.SetAtomicNum(Chem.Atom(random.choice("CNOSB")).GetAtomicNum())
    a.SetNumExplicitHs(0)
    a.SetNoImplicit(False)
 
 
def m_add(m):
    #Adds an atom randomly

    a = random.choice([x for x in m.GetAtoms() if _free_valence(x) > 0])
    j = m.AddAtom(_new_atom(random.choice("CCCNNOSB")))
    order = DOUBLE if _free_valence(a) >= 2 and random.random() < 0.5 else SINGLE
    m.AddBond(a.GetIdx(), j, order)
 
 
def m_ring(m):
    #Fuse two atoms which are between 4-6 bonds apart to give a new 5-7 membered ring

    dm = Chem.GetDistanceMatrix(m)
    n = m.GetNumAtoms()
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if 4 <= dm[i][j] <= 6 and _free_valence(m.GetAtomWithIdx(i)) and _free_valence(m.GetAtomWithIdx(j))]
    i, j = random.choice(pairs)
    m.AddBond(i, j, SINGLE)
 
 
def m_flip(m):
    #Swaps a single for a double bond and vice versa

    b = random.choice(list(m.GetBonds()))
    if b.GetBondType() == SINGLE:
        if _free_valence(b.GetBeginAtom()) and _free_valence(b.GetEndAtom()):
            b.SetBondType(DOUBLE)
    elif b.GetBondType() == DOUBLE:
        b.SetBondType(SINGLE)
 
 
def m_delete(m):
    #Prunes an atom which is at the end (singleton)
    a = random.choice([x for x in m.GetAtoms() if x.GetDegree() == 1])
    m.RemoveAtom(a.GetIdx())

def m_subst(m):
    #Select a random substituion to make

    a = random.choice([x for x in m.GetAtoms() if _free_valence(x) > 0])
    frag = random.choice(_SUBST)
    if frag in ("O", "S"):
        j = m.AddAtom(_new_atom(frag))
        m.AddBond(a.GetIdx(), j, DOUBLE if _free_valence(a) >= 2 else SINGLE)
        return
    f = Chem.RWMol(Chem.MolFromSmiles(frag))
    Chem.Kekulize(f, clearAromaticFlags=True)
    off = m.GetNumAtoms()
    for at in f.GetAtoms():
        m.AddAtom(_new_atom(at.GetSymbol()))
    for b in f.GetBonds():
        m.AddBond(b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off, b.GetBondType())
    m.AddBond(a.GetIdx(), off, SINGLE)
 

MUTATIONS = [(m_swap, 0.25), 
            (m_add, 0.20), 
            (m_ring, 0.20), 
            (m_flip, 0.15), 
            (m_delete, 0.12), 
            (m_subst, 0.08)] #various mutations and different probabilities of these mutations
 
 
def mutate(smiles, n_edits=(1, 2, 3), p_edits=(0.5, 0.25, 0.25)):
    #Makes the relevant mutations
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    m = Chem.RWMol(mol)
    Chem.Kekulize(m, clearAromaticFlags=True)
    ops, weights = [f for f, _ in MUTATIONS], [p for _, p in MUTATIONS]
    for _ in range(random.choices(n_edits, p_edits)[0]):
        try:
            random.choices(ops, weights)[0](m)
        except (IndexError, RuntimeError, ValueError):
            pass                     # no legal site for this edit
    try:
        out = m.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out)
    except Exception:
        return None
 
 
def graph_perturbations(parent_smiles):
    #Mutate parents
    kids = (mutate(s) for s in parent_smiles)
    return [k for k in kids if k is not None]
 

def screen_smiles(inp_smiles):


    conv_list = []
    de_s1_list = []
    de_t1_list = []
    mu1_list = []
    f1_list = []

    for x in range(len(inp_smiles)):

        conv, de_s1, de_t1, mu1, f1 = PPP_CIS.main(inp_smiles[x])

        conv_list.append(conv)
        de_s1_list.append(de_s1)
        de_t1_list.append(de_t1)
        mu1_list.append(mu1)
        f1_list.append(f1)


    import pandas as pd

    df_out = pd.DataFrame({'smiles': inp_smiles,
                        'de_s1': de_s1_list,
                        'de_t1': de_t1_list,
                        'mu1': mu1_list,
                        'f1': f1_list,
                        'conv': conv_list})


    return df_out


def main():

    os.makedirs(out_dir, exist_ok=True)


    ###Randomly pick one of the starting seeds


    # stageA starts from ALL seeds, not one random seed
    inp_smiles = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in seed_list] * (n_start // len(seed_list))

    cache_list = []
    df_pass = pd.DataFrame()

    for x in range(n_generations):

        ###1. perturb
        inp_smiles = graph_perturbations(inp_smiles)
        inp_smiles = [s for s in set(inp_smiles) if sanity_filter.ok_mol(s)]
        if not inp_smiles:
            print(f'no children at generation {x}'); break

        ###2. screen
        df_out = screen_smiles(inp_smiles)

        ###3. hard cuts on convergence, t1 and s1
        all_pass_df = df_out[(df_out['conv'] == True) &
                             (df_out['de_t1'] > t1_lb) &
                             (df_out['de_s1'] > s1_lb)].copy().drop_duplicates('smiles')
        
        if len(all_pass_df) == 0 and len(df_pass) == 0:
            print(f'population died at generation {x}'); break

        ###4. stageA fitness: S1 + 0.3*brightness penalty + 0.01*heavy atoms
        all_pass_df['n_heavy'] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in all_pass_df['smiles']]
        brightness_penalty = np.log(0.1 / all_pass_df['f1'].clip(lower=1e-6)).clip(lower=0)
        all_pass_df['fitness'] = all_pass_df['de_s1'] + bright_w * brightness_penalty + 0.01 * all_pass_df['n_heavy']

        ###5. cache: every new child that passed, with PPP S1 < 1.15, then elitism
        cache_list.append(all_pass_df[all_pass_df['de_s1'] < s1_ub].copy())
        all_pass_df = pd.concat([df_pass, all_pass_df], ignore_index=True).drop_duplicates('smiles').copy()

        ###6. MAP-Elites: keep only the best molecule in each descriptor cell (no n_cull truncation)
        all_pass_df['cell'] = all_pass_df['smiles'].map(cell)
        df_pass = all_pass_df.sort_values('fitness').groupby('cell').head(1).copy()

        ###7. parents drawn uniformly over cells
        inp_smiles = random.choices(df_pass['smiles'].tolist(), k=n_children)

        print(f'gen {x}: cells {len(df_pass)}, min S1 {df_pass.de_s1.min():.2f}, '
              f'mean S1 {df_pass.de_s1.mean():.2f}, mean f1 {df_pass.f1.mean():.3f}, '
              f'cached S1<{s1_ub}: {sum(len(c) for c in cache_list)}', flush=True)

    #8. create the output cache and then save it to the out csv
    out_cache = pd.concat(cache_list).drop_duplicates('smiles').sort_values('de_s1')
    # column names that stageA select_reps.py expects
    output_file_path = f'{out_dir}/{cache_file}'
    file_exists = os.path.exists(output_file_path)


    out_cache.to_csv(
            output_file_path,
            mode="a",
            header=not file_exists,
            index=False,
            lineterminator="\n")





if __name__ == "__main__":

    main()
   
