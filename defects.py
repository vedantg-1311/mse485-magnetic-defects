import numpy as np

def add_defects(neighbors, defect_concentration, defect_type='vacancy', rng_seed = 42):
    #If the neighbor is -1 then it's a vacancy. If it's greater than 0 then it's another atom. 
    #site_type is a 1d array of site_type[i] which returns atoms i type: Cr, vacancy, or substitution, dtype is 'str' 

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

def neighbor_J(neighbors, site_type, J_values):
    #returns a neighbor_J array that looks like neighbors, but the J values for each neighbor are returned rather than the neighbor indecies 
    n_sites = neighbors.shape[0]
    neighbor_J = np.zeros_like(neighbors, dtype=float)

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

            neighbor_J[i, k] = J_values[i_type][neighbor_type]

    return neighbor_J

J_values = {
    'Cr': {'Cr': 1, 'vacancy': 0, 'substitution': 0.5},
    'vacancy': {'Cr': 0, 'vacancy': 0, 'substitution': 0},
    'substitution': {'Cr': 0.5, 'vacancy':0, 'substitution': 0.75}
    } #These numbers are all made up