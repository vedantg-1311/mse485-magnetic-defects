import numpy as np
from config import J_PRISTINE, J_RATIO_O_ATTACHED, J_RATIO_O_SUBSTITUTED

def occupied_sites(site_type):
    """Return True for sites containing a magnetic Cr spin."""
    return site_type != "vacancy"

def add_defects(neighbors, n_bonds, defect_concentration, defect_type='vacancy', rng_seed = 42):
    #returns neighbors_defect, site_type if vacancy and neighbors_defect, bond_type if not 
    if defect_type == 'vacancy':
        return add_vacancy_defects(neighbors, defect_concentration, defect_type='vacancy', rng_seed = rng_seed)
    elif (defect_type == 'oxygen_attached') or (defect_type == 'oxygen_substituted'):
        return add_oxygen_defects(neighbors, n_bonds, defect_concentration, defect_type, rng_seed = rng_seed)
    
def add_vacancy_defects(neighbors, defect_concentration, defect_type='vacancy', rng_seed=42):
    #If the neighbor is -1 then it's a vacancy. If it's greater than 0 then it's another atom. 
    #site_type is a 1d array of site_type[i] which returns atoms i type: Cr or vacancy, dtype is 'str'
    #A rename of the original 'add_defects' function

    n_sites = neighbors.shape[0]
    n_defects = int(n_sites*defect_concentration)
    neighbors_defect = neighbors.copy()

    rng = np.random.default_rng(seed = rng_seed)
    defect_sites = rng.choice(n_sites, n_defects, replace = False)

    if defect_type == 'vacancy':
        defect_id = -1
        neighbors_defect[defect_sites] = defect_id 
        neighbors_to_update = np.isin(neighbors_defect, defect_sites)
        neighbors_defect[neighbors_to_update] = defect_id

    site_type = np.full(n_sites, 'Cr', dtype='<U12')
    site_type[defect_sites] = defect_type

    return neighbors_defect, site_type

def add_oxygen_defects(neighbors, n_bonds, defect_concentration, defect_type = 'oxygen_attached', rng_seed=42):
    #bond_type: it's like site_type but our types are Cr (Cr-I-Cr), Cr-oxygen_substituted-Cr, and Cr-oxygen_attached-Cr

    neighbors_defect = neighbors.copy()

    bond_type = np.full(n_bonds, 'Cr', dtype='<U64') #64 char string. overkill
    n_defects = int(n_bonds * defect_concentration)

    rng = np.random.default_rng(seed=rng_seed)
    defect_bonds = rng.choice(n_bonds, size=n_defects, replace=False)
    bond_type[defect_bonds] = defect_type

    return neighbors_defect, bond_type
    

def neighbor_J(neighbors, bond_neighbors, site_type, bond_type, J_values=None):
    #returns a neighbor_J array that looks like neighbors, but the J values for each neighbor are returned rather than the neighbor indecies 
    if J_values is None:
        J_values = DEFAULT_J_VALUES
    n_sites = neighbors.shape[0]
    couplings = np.zeros_like(neighbors, dtype=float)

    for i in range(n_sites):
        i_type = site_type[i]

        if i_type == 'vacancy':
            continue #The J is already set to 0. 

        for k in range(len(neighbors[i])): #should be 3 everytime
            if neighbors[i,k] < 0:
                continue #skip vacancy neighbors 

            neighbor_type = site_type[neighbors[i, k]]
            if neighbor_type == 'vacancy':
                continue

            bond_index = bond_neighbors[i, k]
            bond_type_string = bond_type[bond_index]

            if bond_type_string == 'Cr':
                couplings[i,k] = J_values[i_type][neighbor_type]
            else: 
                couplings[i,k] = J_values[bond_type_string][neighbor_type]

    return couplings

DEFAULT_J_VALUES = {
    "Cr": {
        "Cr": J_PRISTINE,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_ATTACHED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
    "vacancy": {
        "Cr": 0.0,
        "vacancy": 0.0,
        "oxygen_attached": 0.0,
        "oxygen_substituted": 0.0,
    },
    "oxygen_attached": {
        "Cr": J_RATIO_O_ATTACHED,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_ATTACHED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
    "oxygen_substituted": {
        "Cr": J_RATIO_O_SUBSTITUTED,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_SUBSTITUTED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
}