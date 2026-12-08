#!/usr/bin/env python3
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
import torch
import sys
torch.set_num_threads(1)

device = 'cpu'

EV_PER_HARTREE = 27.211386
BOHR_PER_ANG = 1.0 / 0.529177

# (element, number of pi electrons) -> (valence-state ionisation potential I, on-site repulsion gamma_ii), eV
PARAMS = {
    ("C", 1): (11.16, 11.13),
    ("N", 1): (14.12, 12.34), ("N", 2): (25.59, 16.76),
    ("O", 1): (17.70, 15.23), ("O", 2): (33.90, 21.53),
    ("S", 1): (11.00, 10.00), ("S", 2): (20.00, 10.84),
    ("B", 0): (8.30, 8.68)}


BETA = {Chem.BondType.SINGLE: -2.20, 
        Chem.BondType.DOUBLE: -2.64, 
        Chem.BondType.AROMATIC: -2.39}

PAIR_FACTORS = {
    frozenset(("C", "C")): 1.0,
    frozenset(("C", "N")): 1.0,
    frozenset(("N", "N")): 1.0,
    frozenset(("C", "O")): 1.0,
    frozenset(("N", "O")): 0.9,
    frozenset(("O", "O")): 0.9,
    frozenset(("C", "S")): 0.7,
    frozenset(("N", "S")): 0.7,
    frozenset(("S", "S")): 0.7,
}

def pair_factor(a, b):
    ###runs through the dict and looks for the pair, if nothing is found then boron is present and 0.8 is applied
    return PAIR_FACTORS.get(frozenset((a, b)), 0.8)



def pi_system(mol):

    '''Definitions:
    AROMATIC: electrons are de-localised around the specific system, e.g., benzene ring. meaning that their positions broadly adhere to
            some statistical distribution defined by QM

    KEKULARISE: a method of switching aromatic bonds to alternating double and single bonds

    CONJUGATED: if an atom has a p-orbital and a neighbouring atom with a p-orbital, they combine to form a shared pi orbital, this is
                conjugation

    '''

    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)


    atom_idx_list = []
    pi_electron_num_list = []


    for atom in mol.GetAtoms():

        #A) pre-amble, determine the atom that we're looking at in the rdkit molecule

        atom_idx = atom.GetIdx() # atom index in the rdkit mol
        atom_element = atom.GetSymbol() # atom element in the rdkit mol

        #B) Determine whether the atom is conjugated (has a shared pi orbital)

        conj = any(b.GetIsConjugated() for b in atom.GetBonds()) #simple rdkit check for the flag

        #C) Boron is a special case, it can have a pi orbital but can contribute no electrons
        # other atom types have this but these will be ignored

        if atom_element == "B" and atom.GetDegree() == 3:
            atom_idx_list.append(atom_idx) #append boron
            pi_electron_num_list.append(0) #no electrons contributed by boron

            continue

        #D) If the atom does not live in a conjugated system or it is not an oranic molecule, skip it
        if not conj or atom_element not in "CNOS":
            continue

        #E) Determine how many electrons the atom contributes to the pi orbital system
            #a double bond contributes one electron. but if the system has a nitrogen, oxygen or sulphur with no double bond then this is
            #two electrons

        kek_bonds = kek.GetAtomWithIdx(atom_idx).GetBonds()
        has_double = any(b.GetBondType() == Chem.BondType.DOUBLE for b in kek_bonds)

        if has_double:
            n = 1
        elif atom_element in "NOS":
            n = 2
        else:
            continue


        atom_idx_list.append(atom_idx)
        pi_electron_num_list.append(n)

    return atom_idx_list, pi_electron_num_list



def Hartree_Fock(nocc, gamma, beta, C, I, g, Z):
    
    ###10. Construct the electronic density matrix
    ###
    ###a. Each occupied molecular orbital is a linear combination of our atomic p orbitals.
    ###b. Squaring the coefficients tells us the probability of an electron occupying each atomic basis state.
    ###c. The density matrix sums the contributions from all occupied molecular orbitals, multiplying by two because
    ###   each orbital contains two electrons. I.e., integrating the electronic density matrix over all space should give the number of
    ###   electrons. Therefore, we multiply P by two meaning that the diagonal of P, corresponding to the population number, gives N electrons
    ###d. The diagonal entries describe the expected electron population of each atomic orbital.
    ###e. The off-diagonal entries describe electronic coherence between different atomic orbitals. They are effectively 
    ###   the coefficients of the interference terms in the spatial electron density.
    ###
    ###   The atomic wavefunctions are functions of position r. Combining products of these atomic wavefunctions 
    ###   with the corresponding coefficients in P allows us to reconstruct the electron density at any position in the molecule.
    ###
    ###   However, in PPP we do not explicitly calculate the spatial electron density. We use P directly to calculate the electronic interactions.

    C_occ = C[:, :nocc].to(torch.float64).to(device)
    P = (2 * C_occ @ C_occ.T).to(torch.float64).to(device)
    gamma = gamma.to(torch.float64).to(device)
    beta = beta.to(torch.float64).to(device)
    C = C.to(torch.float64).to(device)
    I = I.to(torch.float64).to(device)
    g = g.to(torch.float64).to(device)
    Z = Z.to(torch.float64).to(device)
    conv_flag = False


    ###11. Do Hartree-Fock optimisation
    gamma_intersite = (gamma.to(device) - torch.diag(g.to(device))).to(device)
    I = I.to(device)
    g = g.to(device)
    Z = Z.to(device)


    for it in range(500):

        ### A) pre-amble
        population = P.diagonal()
        excess_population = (population - Z)

        ### B) Get all of the terms
        t1 = (-I)
        t2 = (beta)
        t3 = (0.5 * population * g)
        t4_coulomb = (gamma_intersite @ excess_population)
        t4_exchange = (-0.5 * P * gamma_intersite)


        ### C) Construct the Fock matrix
        F = torch.diag(t1) + t2 + torch.diag(t3) + torch.diag(t4_coulomb) + t4_exchange


        ### D) Find the density matrix for the new molecular orbitals
        eps, C = torch.linalg.eigh(F)
        C_occ = C[:, :nocc]
        P_new = 2 * C_occ @ C_occ.T


        ### E) Check for convergence
        loss = (P - P_new).abs().max()
        if loss < 1e-8:
            P = P_new
            conv_flag = True
            break

        else:
            P = (0.5*P) + (0.5*P_new)


    return P, eps, C, conv_flag


def PPP_CIS(mol, atom_ids, pi_electrons):

    ###2. Write out the pi orbital system

    n = len(atom_ids)
    pos = {a: k for k, a in enumerate(atom_ids)}

    ###3. Determine the 2D geometry of the atoms contributing to the pi system
    #bonds are rescaled so that the mean bond length is the same as a C-C aromatic bond length: 1.40 angstrom

    rdDepictor.Compute2DCoords(mol)
    xyz = mol.GetConformer().GetPositions()[:, :2]
    blen = np.mean([np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]) for b in mol.GetBonds()])
    r = torch.tensor(xyz[atom_ids] * (1.40 / blen), dtype=torch.float64, device=device)


    ###4. Get t1 and the beginnings of t3 quickly
    elements = [mol.GetAtomWithIdx(a).GetSymbol() for a in atom_ids] # get the elements
    Z_pi_electron_tuple = [(elements[x], pi_electrons[x]) for x in range(len(elements))]

    I_g = [PARAMS[x] for x in Z_pi_electron_tuple]
    I = torch.tensor([x[0] for x in I_g], dtype=torch.float64, device=device)
    g = torch.tensor([x[1] for x in I_g], dtype=torch.float64, device=device)
    Z = torch.tensor(pi_electrons, dtype=torch.float64, device=device)


    ###5. Get the coulomb interaction matrix (gamma + g) (t3 + t4)
    R = (r.unsqueeze(0) - r.unsqueeze(1)).norm(dim=-1)
    gamma = 14.397 / (R + 28.794 / (g[:, None] + g[None])) #Mataga–Nishimoto approximation
    gamma.diagonal().copy_(g)


    ###6. Get the hopping term (t2)

    #A) Define the bond matrix of the pi orbital atoms

    bond_matrix = torch.zeros((n, n), dtype=I.dtype)

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        if i not in pos or j not in pos: #ask whether the atomic indices are in the pi orbitals
            continue

        bond_energy = BETA.get(bond.GetBondType(), -2.20)

        bond_matrix[pos[i], pos[j]] = bond_energy
        bond_matrix[pos[j], pos[i]] = bond_energy

    #B) Get the factor matrix 
    factor_matrix = torch.tensor([[pair_factor(A, B) for B in elements] for A in elements], dtype=torch.float64, device=device)


    ###7. Get the number of occupied molecular orbitals
    ### a. Each atom participating in the pi system contributes one atomic p orbital. If there are N participating atoms, there are N
    ### independent atomic p orbitals.
    ### b. These atomic orbitals are combined to construct N independent molecular orbitals, each of which is a single-electron wavefunction
    ### that can extend across the molecule.
    ### c. Each molecular orbital can accommodate up to two electrons with opposite spins.
    ### d. Under the closed-shell approximation, the ground state is constructed by doubly occupying the lowest energy molecular
    ### orbitals. Therefore, the number of occupied molecular orbitals is half the total number of pi electrons.
    nocc = int(sum(pi_electrons)) // 2
    beta = bond_matrix * factor_matrix


    ###8. Start with a huckel approximation, this is where we ignore the electron interaction terms and just write the self energies and the
    ###   hopping terms in the hamiltonian. Then, we solve the eigenstates of this hamiltonain
    huckel_hamiltonian = torch.diag(-I) + beta


    ###9. Once the Huckel Hamiltonian is obtained, it can be used to find its eigenvectors and corresponding eigenvalues
    ###   eps: These are the energies of the eigenvectors found from the Hamiltonian
    ###   C: These are the coefficients that appear infront of the atomic p orbitals, summing to give the entire molecular orbital
    eps, C = torch.linalg.eigh(huckel_hamiltonian.to(torch.float64))

    ###10. Hartree Fock
    P, eps, C, conv_flag = Hartree_Fock(nocc, gamma, beta, C, I, g, Z)
    if conv_flag == True:


        ###11. Find the virtual states
        '''For CIS, we assume that the virtual / non-occupied molecular orbitals are the excited states. 
        But we also Imagine that we can excite any of the occupied molecular orbitals to any of the excited state molecular orbitals.
        The final excited state exists as a superposition of the virtual excitations, CIS is the process of figuring out everything from there.'''

        occupied_mo_coeff = C[:, :nocc]
        virtual_mo_coeff = C[:, nocc:]

        occupied_energies = eps[:nocc]
        virtual_energies = eps[nocc:]
        n_virtual = n - nocc
        dim = (nocc * n_virtual)


        ###12. Compute the uncorrected excitation energies / transition charges
        '''Explanation: Here, we have taken the energies of the occupied orbitals and computed every possible excitation energy from each orbital
        to every virtual orbital. If there are 3 occupied orbitals and 3 virtual orbitals. Then there are 9 different excitation energies since
        each occupied orbital can go to three different virtual orbitals.'''

        excitation_energies = (virtual_energies.unsqueeze(0) - occupied_energies.unsqueeze(1)).to(torch.float64)
        de = excitation_energies.flatten()


                
        ###13. Next, we construct the transition density coefficients

        '''Explanation: This is very similar to the density matrix, however, it is now the occupied and virtual coefficients which are being
        multiplied to yield the density matrix. Physically, it helps describe the different probabilities associated with a transition, 
        similar to how a ground state density matrix corresponds to the probabilities of various electron distributions.

        The ov object gives dimension: [N_orbitals, N_occupied_orbitals, N_virtual_orbitals]'''
        ov = (occupied_mo_coeff.unsqueeze(2) * virtual_mo_coeff.unsqueeze(1))


        ###14. Here, we compute the coulomb coupling between excitations

        '''Explanation: This is now quite abstract. Physically, in a molecule, electronic transitions are not just discrete objects, they are
        probabilistic events that are all coupled. I.e., an excitation from oc_MO1 to v_MO1 is dependent also on oc_MO2 to v_MO2 since these
        events are both probabilistic events in the same system.

        Therefore, we have to calculate the strength of the coupling between every possible pair of excitation configurations. 
        We do this by calculating the transition density coefficients for each excitation and determining how these interact through the 
        Coulomb interaction matrix (gamma). These coupling strengths form the off-diagonal elements of our excitation Hamiltonian. The 
        diagonal elements describe the  energies of the individual excitation configurations, including their interaction corrections.

        By diagonalising this Hamiltonian, we determine the linear combinations of excitation configurations that form the excited 
        states of the molecule. Strong coupling between configurations can push some excited states to lower energies and others to higher energies, 
        depending on how the configurations combine. This is why the first excitation energy is not necessarily equal
        to the HOMO-LUMO energy gap.'''
        transition_charges = ov.reshape(n, dim)
        coulomb_matrix = transition_charges.T @ gamma @ transition_charges


        ###15. Calculate the direct electron-hole Coulomb interaction

        '''Explanation: Before, we computed the Coulomb coupling between different occupied -> virtual excitation transition densities.
        Now, we must also account for the direct interaction between the excited electron and the hole it leaves behind.

        When an electron is excited from an occupied molecular orbital to a virtual molecular orbital, it leaves behind a deficit of
        negative charge in the occupied orbital. The excited electron and this hole effectively attract one another through the 
        Coulomb interaction.

        To calculate this interaction, we construct products of occupied molecular orbital coefficients and products of virtual molecular
        orbital coefficients. For an individual excitation, these products describe the electron populations of the occupied and virtual 
        orbitals across the atoms.

        More generally, these products also allow us to calculate interaction matrix elements between different excitation configurations.
        This interaction enters the excitation Hamiltonian with a negative sign, reducing the diagonal excitation energies.

        tl:dr: by exciting an electron from occupied -> virtual, we create a virtual orbital in the place of the occupied orbital and vice versa,
        so need to account for this. It's a negative term in the Hamiltonian because it's like an electron hole attraction.'''
        occ_charge = (occupied_mo_coeff.unsqueeze(2) * occupied_mo_coeff.unsqueeze(1))
        vir_charge = (virtual_mo_coeff.unsqueeze(2) * virtual_mo_coeff.unsqueeze(1))


        #Flatten the pairs of occupied and virtual molecular orbitals
        occ_charge_flat = occ_charge.reshape(n, nocc**2)
        vir_charge_flat = vir_charge.reshape(n, n_virtual**2)


        #Calculate the Coulomb interaction between these distributions
        coulomb_hole_matrix = occ_charge_flat.T  @ gamma.to(dtype=torch.float64, device=device) @ vir_charge_flat


        #Restore the individual molecular orbital indices
        coulomb_hole_matrix = coulomb_hole_matrix.reshape(nocc, nocc, n_virtual, n_virtual)


        #Rearrange the indices from (i,j,a,b) to (i,a,j,b)
        coulomb_hole_matrix = coulomb_hole_matrix.permute(0, 2, 1, 3)


        #Convert to the excitation configuration basis
        coulomb_hole_matrix = coulomb_hole_matrix.reshape(dim, dim)


        ###17. Construct the excited state Hamiltonians and then diagonalise
        #differences in the hamiltonians for singlets and triplets reflect the different spin symmertries of excitations (singlet symmetric,
        #triplet antisymmetric)

        dim = nocc * n_virtual
        A_s = torch.diag(de) + (2 * coulomb_matrix - coulomb_hole_matrix).reshape(dim, dim)
        A_t = torch.diag(de) - coulomb_hole_matrix.reshape(dim, dim)


        #diagonalise now to get the excitation energies
        singlet_energies, singlet_coefficients = torch.linalg.eigh(A_s)
        triplet_energies = torch.linalg.eigvalsh(A_t)


        ###18. Calculate the transition dipole moments

        '''Explanation: Each individual occupied -> virtual excitation has a transition charge distribution across the atomic sites.
        By multiplying these transition charges by the atomic positions and summing over the atoms, we obtain the transition dipole moment
        for each individual excitation configuration. The actual excited states are linear combinations of these excitation configurations. 
        Therefore, their transition dipole moments are calculated by combining the individual transition dipoles according to the CIS 
        eigenvector coefficients.'''

        #A) Convert the atomic positions from Angstrom to Bohr
        r_bohr = r.to(dtype=torch.float64, device=device) / 0.529177

        #B) Construct the transition charge distribution for each excitation
        transition_charges = occupied_mo_coeff.unsqueeze(2) * virtual_mo_coeff.unsqueeze(1)
        transition_charges = transition_charges.reshape(n, dim).to(dtype=torch.float64, device=device)

        #C) Calculate the transition dipole for each individual excitation
        #The sqrt(2) accounts for the spin-adapted singlet configuration
        individual_transition_dipoles = -np.sqrt(2) * transition_charges.T @ r_bohr

        #D) Combine the transition dipoles according to the CIS eigenvectors
        transition_dipoles = singlet_coefficients.T @ individual_transition_dipoles

        #E) Calculate the magnitude of each transition dipole
        transition_dipole_magnitudes = transition_dipoles.norm(dim=-1)

        #F) Convert the transition dipoles from atomic units to Debye
        transition_dipoles_debye = transition_dipole_magnitudes * 2.541746


        ###19 Convert to oscillator strengths

        #A) Convert the excitation energies from eV to Hartree
        singlet_energies_hartree = singlet_energies / 27.211386

        #B) Calculate the oscillator strengths
        oscillator_strengths = (2 / 3) * singlet_energies_hartree * transition_dipole_magnitudes**2

        #C) Extract the properties of the first excited singlet state
        de_s1 = singlet_energies[0].item()
        de_t1 = triplet_energies[0].item()
        mu1 = transition_dipoles_debye[0].item()
        f1 = oscillator_strengths[0].item()

    else:
        de_s1 = 1e6
        de_t1 = 1e6
        mu1 = 0
        f1 = 0


    return conv_flag, de_s1, de_t1, mu1, f1


def main(inp_smiles):

    ###1. Check for invalid mols
    if not inp_smiles:
        return False, 10000, 10000, 0, 0

    mol = Chem.MolFromSmiles(inp_smiles)
    if mol is None:
        return False, 10000, 10000, 0, 0

    ###2. Get the pi systems
    atom_ids, pi_electrons = pi_system(mol)
    n_electrons = sum(pi_electrons)
    nocc = n_electrons // 2

    ###3. Check for invalid pi system
    if n_electrons % 2 or not (0 < nocc < len(atom_ids)):
        return False, 10000, 10000, 0, 0

    ###4. Run through
    return PPP_CIS(mol, atom_ids, pi_electrons)

if __name__ == "__main__":

    try:
        main()
    except AttributeError:
        _, error_message, _ = sys.exc_info()
        print(error_message)
   