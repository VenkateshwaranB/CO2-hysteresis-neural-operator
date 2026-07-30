"""
Standalone CMG SR3 reader (HDF5) — core functions extracted verbatim from
COMPLETE_TWO_PHASE/Cmg_output_processor.py so importing it has NO module-level
side effects (the original file runs batch loops on import).

Original SR3 reader: Copyright 2023 Nikolai Andrianov, nia@geus.dk

Usage:
    from sr3_reader import read_SR3, get_spatial_properties
    sr3 = read_SR3(path)
    ni, nj, nk = sr3.grid.cart_dims               # (25, 25, 5)
    sp_ind, sp = get_spatial_properties(sr3, ['SG', 'SW', 'SGDTHY'])
    sp['SG'].shape   # (ntimes, n_cells) == (T, 3125)
    sr3.times['Days']  # day value per valid time index
"""

import h5py
import math
from datetime import datetime
import numpy as np
import pandas as pd
import time


class RawHDF:
    class Grid:
        class Cells:
            def __init__(self):
                self.centroids = np.array([])
                self.volumes = np.array([])
                self.corners = np.array([])
                self.inactive = np.array([])

        def __init__(self):
            self.cells = RawHDF.Grid.Cells()
            self.cart_dims = []
            self.grid_dim = 0
            self.n_cells = None
            self.n_active_cells = None

    def __init__(self, file, timeout):
        self.data = {}
        self.names = []
        self.file = file
        self.start_time = time.time()
        self.timeout = timeout
        self.times = pd.DataFrame()
        self.valid_dates_ind = []
        self.comp_name = []
        self.sp_name = []
        self.acronym_desc_short = {}
        self.acronym_desc_long = {}
        self.grid = RawHDF.Grid()
        self.units = {}

    def __call__(self, name, h5obj):
        if hasattr(h5obj, 'dtype') and name not in self.names:
            self.names += [name]
            dataset = np.array(self.file[name][:])
            self.data[name] = dataset
        return None


def read_SR3(infile, timeout=60):
    try:
        sr3_file = h5py.File(infile, 'r')
        sr3 = RawHDF(sr3_file, timeout)
    except Exception:
        raise IOError('Cannot open ' + infile + ' as a HDF file..')

    sr3_file.visititems(sr3)

    # Extract report time instants
    assert ('General/MasterTimeTable' in sr3.data)
    td = []
    date = []
    shift = 0
    for n, t in enumerate(sr3.data['General/MasterTimeTable']):
        day = math.floor(t[2])
        frac = t[2] % 1
        hour = math.floor(frac * 24)
        frac = (frac * 24) % 1
        minute = math.floor(frac * 60)
        frac = (frac * 60) % 1
        second = math.floor(frac * 60)
        date_str = str(day) + ' ' + str(hour) + ':' + str(minute) + ':' + str(second)

        try:
            dt = datetime.strptime(date_str, "%Y%m%d %H:%M:%S")
            td.append(t[1])
            date.append(dt)
            sr3.valid_dates_ind.append(n + shift)
        except Exception:
            print('Skipping the encountered non-valid date ' + date_str)
            sr3.valid_dates_ind.append(-1)
            shift -= 1

    sr3.times['Date'] = date
    sr3.times['Days'] = td

    # Component names
    for name in sr3.data['General/ComponentTable']:
        name_str = str(name)
        sr3.comp_name.append(name_str.split('\'')[1])

    # Spatial properties
    for key in sr3.data:
        if 'SpatialProperties/000000/' in key:
            sr3.sp_name.append(key.split('SpatialProperties/000000/')[1])

    # Acronym descriptions
    for name in sr3.data['General/NameRecordTable']:
        acronym = str(name[0]).split('\'')[1]
        desc_short = str(name[1]).split('\'')[1]
        desc_long = str(name[2]).split('\'')[1]
        sr3.acronym_desc_short[acronym] = desc_short
        sr3.acronym_desc_long[acronym] = desc_long

    # Grid structure
    get_grid(sr3)
    get_units(sr3)

    return sr3


def get_spatial_properties(sr3, sel_names, activeonly=True, verbose=True):
    if type(sel_names) is not list:
        if type(sel_names) is str:
            sel_names = [sel_names]
        else:
            print('Usage: get_spatial_properties(sr3, <list of CVM acronyms>')
            return {}, []

    sp = {}
    sp_ind = []
    for name in sel_names:
        prop = []
        for key in sr3.data:
            if 'SpatialProperties' in key:
                key_parts = key.split('/')
                ind_time = key_parts[1]
                try:
                    key_var = key.split('SpatialProperties/' + ind_time + '/')[-1]
                except Exception:
                    key_var = ''
                if name == key_var:
                    try:
                        i = int(ind_time)
                    except Exception:
                        raise ValueError('Cannot convert the index ' + ind_time + ' for the component ' + name)

                    if i not in sp_ind:
                        vi = sr3.valid_dates_ind[i]
                        if vi != -1:
                            sp_ind.append(vi)

                    prop.append(sr3.data[key])

        if not prop:
            if verbose:
                print('Error: ' + name + ' not found among the SR3 spatial parameters! Empty array returned..')
            tmp = prop
        else:
            tmp = np.array(prop)
            ntimes = tmp.shape[0]
            n = tmp.shape[1]

            if sr3.grid.n_active_cells:
                if n == sr3.grid.n_active_cells:
                    ina = np.tile(sr3.grid.cells.inactive, ntimes)
                    tmp = np.zeros(sr3.grid.n_cells * ntimes)
                    tmp[~ina] = np.array(prop).flatten()
                    tmp = np.reshape(tmp, (ntimes, sr3.grid.n_cells))

        sp[name] = tmp

    return sp_ind, sp


def get_grid(sr3):
    (sp_ind, sp) = get_spatial_properties(sr3, 'GRID/ICSTPS', activeonly=False)
    inactind = sp['GRID/ICSTPS'] == 0
    sr3.grid.cells.inactive = inactind[0]
    sr3.grid.n_active_cells = np.count_nonzero(~sr3.grid.cells.inactive)
    sr3.grid.n_cells = len(sr3.grid.cells.inactive)

    (sp_ind, sp) = get_spatial_properties(sr3, ['GRID/BLOCKDEPTH', 'GRID/BLOCKSIZE',
                                                'GRID/IGNTFR', 'GRID/IGNTGT', 'GRID/IGNTID', 'GRID/IGNTJD',
                                                'GRID/IGNTKD', 'GRID/IGNTNC', 'GRID/IGNTNS', 'GRID/IGNTZA'],
                                            activeonly=False)

    assert sp_ind[0] == 0, 'The grid properties are not provided at t=0 only!'

    Ni = int(sp['GRID/IGNTID'][0])
    Nj = int(sp['GRID/IGNTJD'][0])
    Nk = int(sp['GRID/IGNTKD'][0])
    sr3.grid.cart_dims = (Ni, Nj, Nk)
    sr3.grid.grid_dim = sum(1 for n in sr3.grid.cart_dims if n > 1)


def get_units(sr3):
    for element in sr3.data['General/UnitsTable']:
        name = str(element[1])
        unit = str(element[2])
        name = name.split('\'')[1]
        unit = unit.split('\'')[1]
        sr3.units[name] = unit
