#!/usr/bin/env python3

import h5py
import numpy as np
import multiprocessing as mp

from pymatgen.io.vasp import Vasprun
from pymatgen.io.vasp.inputs import Potcar
from pymatgen.io.vasp.outputs import Wavecar
from pawpyseed.core.wavefunction import Wavefunction, CoreRegion
from pawpyseed.core.momentum import MomentumMatrix
from pawpyseed.core import pawpyc

from functools import partial
from tqdm import tqdm

def load_h5group_as_dict(h5group):
    '''
    Converts an h5py.Group object into a dictionary of np.ndarrays. Used for testing purposes.
    '''
    out = {}

    for key, value in h5group.items():
        if isinstance(key, bytes):
            key = key.decode('utf-8')

        if isinstance(value, h5py.Dataset):
            out[key] = value[()]
        elif isinstance(value, h5py.Group):
            out[key] = load_h5group_as_dict(value)
        else:
            out[key] = None

    return out

def get_data(vasprun_file):
    import numpy as np
    from pymatgen.io.vasp import Vasprun
    from pymatgen.electronic_structure.core import Spin

    vr = Vasprun(vasprun_file)

    structure = vr.final_structure
    a_vecs = structure.lattice.matrix
    b_vecs = structure.lattice.reciprocal_lattice.matrix
    pc_vol_A = structure.lattice.volume
    k_red = np.array(vr.actual_kpoints)
    k_weight = np.array(vr.actual_kpoints_weights)*2
    n_k = len(k_red)

    energy = vr.eigenvalues[Spin.up][:,:,0] - vr.efermi # Eigenenergies taken from first spin channel only
    n_elec = int(vr.parameters['NELECT'])
    n_val = int(n_elec/2)
    n_k = len(vr.actual_kpoints)
    n_bands = energy.shape[1]
    n_cond = n_bands - n_val

    return {
        'n_elec': n_elec,
        'n_k': n_k,
        'n_bands': n_bands,
        'n_val': n_val,
        'n_cond': n_cond,
        'energy': energy.T,
        'a_vecs_A': a_vecs,
        'b_vecs_A': b_vecs,
        'k_red': k_red,
        'k_weight': k_weight,
        'pc_vol_A': pc_vol_A,
        'structure': structure,
        'symprec': vr.parameters['SYMPREC'],
        'kgrid': vr.kpoints.kpts[-1]
    }


def get_wavefunction_data(wavecar_filename):
    import numpy as np
    from tqdm.auto import tqdm
    from pymatgen.io.vasp.outputs import Wavecar

    wc = Wavecar(wavecar_filename)
    nkpts = wc.nk
    nbands = wc.nb

    all_gpoints = np.concatenate(wc.Gpoints).astype(int)
    unique_gpoints = np.unique(all_gpoints, axis=0)
    ngpoints = len(unique_gpoints)

    # create a dictionary mapping of gpoint: index
    # the gpoints are converted to tuples of ints,
    # as lists cannot be used as dictionary keys
    g_index_map = dict(zip(map(tuple, unique_gpoints), np.arange(ngpoints)))

    # create empty wavefunction data array
    wfc_data = np.zeros((nbands, nkpts, ngpoints), dtype=complex)

    for kpt in tqdm(range(nkpts), total=nkpts):
        gpoints = wc.Gpoints[kpt].astype(int)

        # put coeffs with shape (ngpoints, nbands)
        coeffs = np.column_stack(wc.coeffs[kpt])

        # get the position of each gpoint in the unique_gpoints array
        # using the index mapping
        order = np.array([g_index_map[g] for g in map(tuple, gpoints)])

        wfc_data[:, kpt, order] = coeffs.T

    return unique_gpoints, ngpoints, wfc_data

def _build_momentum_matrix(
        wavecar_file,
        potcar_file,
        vasprun_file,
        cutoff
    ):

    # Set up Wavefunction and MomentumMatrix objects
    vr = Vasprun(vasprun_file)
    structure = vr.final_structure
    dim = np.array([vr.parameters["NGX"], vr.parameters["NGY"], vr.parameters["NGZ"]])
    symprec = vr.parameters["SYMPREC"]
    potcar = Potcar.from_file(potcar_file)
    pwf = pawpyc.PWFPointer(wavecar_file, vr)
    
    wf = Wavefunction(
            structure, 
            pwf, 
            CoreRegion(potcar), 
            dim, 
            symprec, 
            True
    )

    mm = MomentumMatrix(wf, cutoff)

    return wf, mm

_wf_worker = None
_mm_worker = None
_nbands_worker = None
_ngpoints_worker = None

def _compute_wfc(kpt_idx):

    result = np.empty(
        (_nbands_worker, _ngpoints_worker),
        dtype=np.complex128
    )

    for band_idx in range(_nbands_worker):
        result[band_idx] = _mm_worker.get_reciprocal_fullfw(
            band_idx, 
            kpt_idx, 
            0
        )

    return result

def get_wavefunction_data_pawpy(
        wavecar_file,
        potcar_file,
        vasprun_file,
        cutoff=1000,
        nprocs=1
    ):

    global _wf_worker, _mm_worker, _nbands_worker, _ngpoints_worker
    
    wf, mm = _build_momentum_matrix(
        wavecar_file,
        potcar_file,
        vasprun_file,
        cutoff,
    )

    nbands = wf.nband
    nkpts = wf.nwk
    gpoints = mm.momentum_grid
    ngpoints = len(gpoints)

    wfc_data = np.zeros((nbands, nkpts, ngpoints), dtype=complex)

    _wf_worker = wf
    _mm_worker = mm
    _nbands_worker = nbands
    _ngpoints_worker = ngpoints

    def add_to_result(wfc_term, kpt_idx):
        wfc_data[:, kpt_idx] = wfc_term
        progress_bar.update(1)

    def on_error(e):
        print(f"\n\u274c worker failed: {e}", flush=True)

    with tqdm(total=nkpts) as progress_bar:    

        ctx = mp.get_context('fork')

        with ctx.Pool(processes=nprocs) as pool:

            for kpt_idx in range(nkpts):
                pool.apply_async(
                    _compute_wfc,
                    args=(kpt_idx,),
                    callback=partial(add_to_result, kpt_idx=kpt_idx),
                    error_callback=on_error
                )

            pool.close()
            pool.join()

        _wf_worker = None
        _mm_worker = None
        _nbands_worker = None
        _ngpoints = None

    return gpoints, ngpoints, wfc_data

def vasp_to_exceedDM( 
        vasprun_filename='vasprun.xml',
        wavecar_filename='WAVECAR',
        potcar_filename='POTCAR',
        outfile='DM_electron_configuration.hdf5',
        all_electron=True,
        cutoff=1000,
        bandgap=None,
        nprocs=1
    ):

    data = get_data(vasprun_filename)

    # Prepare data

    num_kpoints = data['n_k']
    num_valence = data['n_val']
    num_conduct = data['n_cond']
    if bandgap is not None:
        HOS_energy = data['energy'][:num_valence].max()
        LUS_energy = data['energy'][num_valence:].min()
        data['energy'][num_valence:] += bandgap + HOS_energy - LUS_energy

    if all_electron:
        unique_gpoints, ngpoints, wfc_data = get_wavefunction_data_pawpy(
            wavecar_filename, 
            potcar_filename, 
            vasprun_filename, 
            cutoff=cutoff,
            nprocs=nprocs
        )
    else:
        unique_gpoints, ngpoints, wfc_data = get_wavefunction_data(wavecar_filename)

    with h5py.File(outfile, 'w') as h5file:
        # Write structure information
        structure = data['structure']
        structure_group = h5file.create_group('structure')
        structure_group.create_dataset(
            'cell', 
            data=structure.lattice.matrix
        )
        structure_group.create_dataset(
            'positions', 
            data=structure.frac_coords
        )
        structure_group.create_dataset(
            'numbers',
            data=structure.atomic_numbers
        )
        structure_group.create_dataset('symprec', data=data['symprec'])

        # Initially we only consider PW_basis states (i. e. valence to conduction transitions)
        for state, num_bands in zip(['init', 'fin'], [num_valence, num_conduct]):
            for key in ['config', 'state_info']:
                group_path = f'elec_states/{state}/bloch/PW_basis/{key}'
                h5file.create_group(group_path)

            # Write the list of G-reciprocal vectors
            G_group = h5file[f'elec_states/{state}/bloch/PW_basis/config']
            G_group.create_dataset('G_list_red', data=unique_gpoints.T)

            # List of Z_eff parameters for each state. Set to 1 for now.
            num_states = num_kpoints * num_bands
            state_group = h5file[f'elec_states/{state}/bloch/PW_basis/state_info']
            state_group.create_dataset('kgrid', data=data['kgrid'])
            state_group.create_dataset('Zeff_list', data=np.ones(num_states, dtype=np.int32))

            # Raw energies of all states
            index_slice = slice(None, num_valence) if state == 'init' else slice(num_valence, None)
            energies = data['energy'][index_slice]
            state_group.create_dataset('energy_list', data=energies.flatten())

            # Band Fortran index for each energy
            band_indices = np.arange(1, num_bands + 1, dtype=np.int32)[:, None]
            if state == 'init':
                band_indices = band_indices[::-1]
            band_indices = np.broadcast_to(band_indices, energies.shape)
            state_group.create_dataset('i_list', data=band_indices.flatten())

            # Jacobian weights
            jac_weights = np.empty(num_states, dtype=np.float64)
            jac_weights.fill(1 / num_kpoints)
            state_group.create_dataset('jac_list', data=jac_weights)

            # K-point Fortran index for each energy
            k_indices = np.arange(num_kpoints, dtype=np.int32)[None]
            k_indices = np.broadcast_to(k_indices, energies.shape)
            state_group.create_dataset('k_id_list', data=k_indices.flatten() + 1)

            # K-points at each flattened energy
            k_points = data['k_red'][k_indices]
            state_group.create_dataset('k_vec_red_list', data=k_points.T)

            # Real and imaginary components of the wavefunction
            for number_type in ['r', 'c']:
                state_group.create_group(f'u_FT_{number_type}')

            real_group = state_group['u_FT_r']
            imag_group = state_group['u_FT_c']

            wavefunction = wfc_data[index_slice]
            if state == 'init':
                wavefunction = wavefunction[::-1]

            for i, band in enumerate(wavefunction):
                for k, components in enumerate(band[:, None]):
                    label = f'n_{i*num_kpoints + k + 1}'
                    real_group.create_dataset(label, data=components.real)
                    imag_group.create_dataset(label, data=components.imag)

if __name__ == '__main__':

    from argparse import ArgumentParser

    parser = ArgumentParser(description="Convert VASP output data into EXCEED-DM electronic configuration file")
    parser.add_argument('-v', '--vasprun', type=str, default='vasprun.xml', help='Path to vasprun.xml file.')
    parser.add_argument('-w', '--wavecar', type=str, default='WAVECAR', help='Path to WAVECAR file.')
    parser.add_argument('-p', '--potcar', type=str, default='POTCAR', help='Path to POTCAR file.')
    parser.add_argument('-o', '--outfile', type=str, default='DM_electron_configuration.hdf5', help='Output filename.')
    parser.add_argument('-c', '--cutoff', type=float, default=1000, help='PawPySeed cutoff energy in eV for all electron reconstruction.')
    parser.add_argument('-b', '--bandgap', type=float, default=None, help='Bandgap value to do a scissor cut correction if passed.')
    parser.add_argument('--no-all-electron', action='store_true', help='Disables all-electron reconstruction.')
    parser.add_argument('--nprocs', type=int, default=1, help='Number of processes.')
    args = parser.parse_args()

    vasp_to_exceedDM(
        vasprun_filename=args.vasprun,
        wavecar_filename=args.wavecar,
        potcar_filename=args.potcar,
        outfile=args.outfile,
        all_electron=not args.no_all_electron,
        cutoff=args.cutoff,
        bandgap=args.bandgap,
        nprocs=args.nprocs
    )
