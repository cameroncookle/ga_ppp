"""
Structural sanity filter for PPP-CIS generators, with charge-transfer (CT) artefact checks.
 
Run it on every candidate BEFORE calling PPP:
 
    from sanity_filter_ct import ok_mol
 
    if not ok_mol(smiles):
        continue                       # skip this molecule
 
    ok, reason = ok_mol(smiles, explain=True)   # for debugging: tells you which rule failed
 
From the command line:
    python sanity_filter_ct.py "SMILES1" "SMILES2" ...
 
The checks run in this order (first failure wins):
    1. Basic sanity      - parses, neutral, closed shell, one fragment, size
    2. Elements          - allowed elements, boron and sulfur valence
    3. Rings             - ring sizes, no bridgeheads/spiro, mostly ring atoms, mostly conjugated
    4. Bonds             - banned element pairs, N-N only aromatic or azo
    5. Functional groups - unstable or tautomer-prone groups
    6. CT artefact rules - the groups that make PPP predict fake low CT states
    7. Synthetic access  - optional SA score cut
 
Every limit is a named setting in the SETTINGS block below, so you can change it in one place.
"""
import os
import sys
 
from rdkit import Chem
from rdkit.Chem import RDConfig, rdMolDescriptors
 
 
# =============================================================================
# SETTINGS - edit these
# =============================================================================
 
# --- basic size and composition ---
ALLOWED_ELEMENTS = {"B", "C", "N", "O", "S"}   # add "F", "Cl" if your token pool has halogens
MIN_HEAVY_ATOMS = 4
MAX_HEAVY_ATOMS = 30
 
# --- rings ---
SMALLEST_RING = 5
LARGEST_RING = 7
MIN_RING_ATOM_FRACTION = 0.50        # at least half the heavy atoms must be in a ring
MIN_CONJUGATED_FRACTION = 0.75       # at least 3/4 of heavy atoms must be conjugated
 
# --- bonds: element pairs that may never be directly bonded ---
BANNED_ELEMENT_PAIRS = [
    ("O", "O"),
    ("N", "O"),
    ("S", "S"),
    ("B", "B"),
    ("B", "S"),
    ("N", "S"),
]
 
# --- functional groups ---
MAX_ALDEHYDES_PLUS_EXO_CH2 = 2
 
# --- CT artefact rules (new) ---
USE_CT_RULES = True                  # set False to get the old behaviour
MAX_NH_ON_SP2_CARBON = 2             # NH / NH2 groups on a double-bonded or aromatic C (1 would reject stageA hits B and H)
MAX_LONE_PAIR_DONOR_FRACTION = 0.20  # lone-pair N/O/S donors as a fraction of all pi atoms (B and H sit at 0.17)
MIN_RINGS = 1                        # 1 so single-ring GA seeds survive; use 2-3 only for post-GA filtering
BAN_ENEDIAMINE = False               # extra: N-C=C-N outside rings (stricter, untested on stageA hits)
BAN_12_DICARBONYL = False            # extra: C(=O)C=O, often a dark n->pi* S1 (would also hit the dione family)
 
# --- synthetic accessibility ---
MAX_SA_SCORE = 4.5                   # set to None to switch off
 
 
# =============================================================================
# SMARTS patterns
# =============================================================================
 
# Groups that are unstable, reactive, or tautomerise to something else.
FUNCTIONAL_GROUP_BANS = {
    "cumulene (C=C=C)":           "[*]=[*]=[*]",
    "triple bond other than C#N": "[$([#6]#[#6]),$([#7]#[#7]),$([#6]#[#8]),$([#6]#[#16]),$([#6]#[#5])]",
    "triple bond on non C/N":     "[!#6;!#7]#*",
    "S double bond":              "[#16]=*",
    "hypervalent S":              "[SX3,SX4,SX5,SX6]",
    "enol":                       "[OX2H]-[CX3]=[CX3]",
    "imidic acid":                "[OX2H]-[CX3]=[NX2]",
    "thiol":                      "[SX2H]",
    "carboxylic acid":            "[CX3](=O)[OX2H]",
    "3 consecutive C=O":          "[#6](=O)[#6](=O)[#6](=O)",
    "terminal BH2":               "[BX3H2]",
    "terminal =NH":               "[NX2H]=*",
    "divinylamine NH2":           "[NH2]-C(=C)-C=C",
    "2-hydroxyazine":             "[OH]c1[n]cc[c,n][c,n]1",
    "2-hydroxyazine (b)":         "[OH]c1nccc[c,n]1",
    "4-hydroxyazine":             "[OH]c1cc[n]cc1",
    "hydroxypyrrole-type":        "[OH]c1ccc[n]1",
}
 
# Groups that make PPP predict a fake, very low charge-transfer S1.
# (Found in all 63 TDDFT-checked GA molecules; TDDFT put them 1.9 eV higher than PPP.)
CT_ARTEFACT_BANS = {
    # C=C carrying two non-aromatic N, e.g. C=C(N)N
    "ketene aminal":     "[#6]=[#6]([#7;!a])[#7;!a]",
    # N-C=C-N outside aromatic rings, both N amine-like (not imine N)
    "enediamine":        "[#7;!a;!$(N=*)][#6;!a]=[#6;!a][#7;!a;!$(N=*)]",
    # C(=O)C=O: gives dark n->pi* states that PPP cannot see at all
    "1,2-dicarbonyl":    "[#6](=O)[#6]=O",
}
 
AZO = Chem.MolFromSmarts("[#6]-[#7]=[#7]-[#6]")
ALDEHYDE = Chem.MolFromSmarts("[CX3H1](=O)[#6]")
EXO_CH2 = Chem.MolFromSmarts("[CH2]=[#6,#7]")
NH_ON_SP2_CARBON = Chem.MolFromSmarts("[NX3;H1,H2]-[#6X3,c]")   # amine-type N-H only; pyrrole [nH] not counted
 
FUNCTIONAL_GROUP_PATTERNS = {name: Chem.MolFromSmarts(s) for name, s in FUNCTIONAL_GROUP_BANS.items()}
CT_PATTERNS = {name: Chem.MolFromSmarts(s) for name, s in CT_ARTEFACT_BANS.items()}
BANNED_PAIRS = {frozenset(pair) for pair in BANNED_ELEMENT_PAIRS}
 
 
# Optional SA scorer (ships with RDKit's Contrib folder)
try:
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
except ImportError:
    sascorer = None
 
 
# =============================================================================
# Helper functions
# =============================================================================
 
def nn_bond_is_allowed(mol, bond):
    """An N-N bond is allowed only if it is aromatic, or part of a C-N=N-C azo group."""
    if bond.GetIsAromatic():
        return True
    bond_atoms = {bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()}
    for match in mol.GetSubstructMatches(AZO):
        azo_nitrogens = set(match[1:3])
        if bond_atoms <= azo_nitrogens:
            return True
    return False
 
 
def count_nh_on_sp2_carbon(mol):
    """Number of (amine N-H, sp2 carbon) bonds; aromatic pyrrole-type [nH] is not counted."""
    return len(mol.GetSubstructMatches(NH_ON_SP2_CARBON))
 
 
def lone_pair_donor_fraction(mol):
    """
    Fraction of pi atoms that are lone-pair donors, counted the way PPP counts them:
    a conjugated N, O or S with no double bond (amine N, pyrrole N, ether O, thiophene S).
    """
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
 
    n_pi_atoms = 0
    n_donors = 0
    for atom in kekule.GetAtoms():
        is_conjugated = any(b.GetIsConjugated() for b in atom.GetBonds())
        if not is_conjugated:
            continue
        has_double_bond = any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds())
        if has_double_bond:
            n_pi_atoms += 1
        elif atom.GetSymbol() in ("N", "O", "S"):
            n_pi_atoms += 1
            n_donors += 1
 
    if n_pi_atoms == 0:
        return 0.0
    return n_donors / n_pi_atoms
 
 
# =============================================================================
# Main filter
# =============================================================================
 
def ok_mol(x, sa_max=MAX_SA_SCORE, use_ct_rules=USE_CT_RULES, explain=False):
    """
    Return True if the molecule passes every rule.
    x can be a SMILES string or an RDKit Mol.
    With explain=True, return (passed, reason) instead.
    """
 
    def result(passed, reason="ok"):
        return (passed, reason) if explain else passed
 
    # ---------------------------------------------------------------- 1. basic sanity
    mol = Chem.MolFromSmiles(x) if isinstance(x, str) else x
    if mol is None:
        return result(False, "unparsable SMILES")
 
    if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
        return result(False, "charged")
 
    if any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms()):
        return result(False, "radical")
 
    if len(Chem.GetMolFrags(mol)) != 1:
        return result(False, "multiple fragments")
 
    n_heavy = mol.GetNumAtoms()
    if n_heavy < MIN_HEAVY_ATOMS or n_heavy > MAX_HEAVY_ATOMS:
        return result(False, f"size {n_heavy} heavy atoms")
 
    # ---------------------------------------------------------------- 2. elements
    for atom in mol.GetAtoms():
        element = atom.GetSymbol()
 
        if element not in ALLOWED_ELEMENTS:
            return result(False, f"element {element} not allowed")
 
        if element == "B":
            n_bonds = atom.GetDegree() + atom.GetTotalNumHs()
            if n_bonds != 3 or atom.GetDegree() < 2:
                return result(False, "boron not 3-coordinate with >=2 heavy neighbours")
 
        if element == "S" and atom.GetTotalValence() != 2:
            return result(False, "sulfur not divalent")
 
    # ---------------------------------------------------------------- 3. rings
    ring_info = mol.GetRingInfo()
 
    for ring in ring_info.AtomRings():
        if len(ring) < SMALLEST_RING or len(ring) > LARGEST_RING:
            return result(False, f"{len(ring)}-membered ring")
 
    if rdMolDescriptors.CalcNumBridgeheadAtoms(mol) > 0:
        return result(False, "bridgehead atom")
 
    if rdMolDescriptors.CalcNumSpiroAtoms(mol) > 0:
        return result(False, "spiro atom")
 
    n_ring_atoms = sum(1 for atom in mol.GetAtoms() if ring_info.NumAtomRings(atom.GetIdx()) > 0)
    if n_ring_atoms < MIN_RING_ATOM_FRACTION * n_heavy:
        return result(False, "too few ring atoms")
 
    n_conjugated = sum(1 for atom in mol.GetAtoms() if any(b.GetIsConjugated() for b in atom.GetBonds()))
    if n_conjugated < MIN_CONJUGATED_FRACTION * n_heavy:
        return result(False, "too few conjugated atoms")
 
    # ---------------------------------------------------------------- 4. bonds
    for bond in mol.GetBonds():
        el_1 = bond.GetBeginAtom().GetSymbol()
        el_2 = bond.GetEndAtom().GetSymbol()
        pair = frozenset((el_1, el_2))
 
        if pair in BANNED_PAIRS:
            return result(False, f"banned bond {el_1}-{el_2}")
 
        if pair == frozenset({"N"}) and not nn_bond_is_allowed(mol, bond):
            return result(False, "N-N bond not aromatic or azo")
 
    # ---------------------------------------------------------------- 5. functional groups
    for name, pattern in FUNCTIONAL_GROUP_PATTERNS.items():
        if mol.HasSubstructMatch(pattern):
            return result(False, name)
 
    n_aldehyde = len(mol.GetSubstructMatches(ALDEHYDE))
    n_exo_ch2 = len(mol.GetSubstructMatches(EXO_CH2))
    if n_aldehyde + n_exo_ch2 > MAX_ALDEHYDES_PLUS_EXO_CH2:
        return result(False, "too many aldehydes / exo-CH2")
 
    # ---------------------------------------------------------------- 6. CT artefact rules
    if use_ct_rules:
        for name, pattern in CT_PATTERNS.items():
            if name == "enediamine" and not BAN_ENEDIAMINE:
                continue
            if name == "1,2-dicarbonyl" and not BAN_12_DICARBONYL:
                continue
            if mol.HasSubstructMatch(pattern):
                return result(False, f"CT: {name}")
 
        n_nh = count_nh_on_sp2_carbon(mol)
        if n_nh > MAX_NH_ON_SP2_CARBON:
            return result(False, f"CT: {n_nh} NH groups on sp2 carbon")
 
        if ring_info.NumRings() < MIN_RINGS:
            return result(False, f"CT: fewer than {MIN_RINGS} rings")
 
        donor_fraction = lone_pair_donor_fraction(mol)
        if donor_fraction > MAX_LONE_PAIR_DONOR_FRACTION:
            return result(False, f"CT: lone-pair donor fraction {donor_fraction:.2f}")
 
    # ---------------------------------------------------------------- 7. synthetic accessibility
    if sa_max is not None and sascorer is not None:
        sa_score = sascorer.calculateScore(mol)
        if sa_score > sa_max:
            return result(False, f"SA score {sa_score:.1f}")
 
    return result(True)
 
 
if __name__ == "__main__":
    for smiles in sys.argv[1:]:
        passed, reason = ok_mol(smiles, explain=True)
        print(f"{'PASS' if passed else 'FAIL'}  {reason:40s}  {smiles}")
 