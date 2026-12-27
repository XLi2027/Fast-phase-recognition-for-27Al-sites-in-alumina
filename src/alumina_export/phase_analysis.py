"""Infer the NMR phase of each Al site in a VASP structure."""

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from ase.io import read
from dscribe.descriptors import SOAP
from pymatgen.core import Structure
from sklearn.preprocessing import StandardScaler

from alumina_export.phase_rules import COLOR_MAP, coordination_value, identify_2d

CS_SOAP = (2, 9, 8)
CQ_SOAP = (4, 7, 3)
ETA_MODELS = {
    6: ((6, 5, 1), "final_eta_bin_model_all.joblib"),
    5: ((6, 6, 4), "final_eta_bin_model_Al_V.joblib"),
    4: ((2, 10, 3), "final_eta_bin_model_Al_IV.joblib"),
}
PHASE_ORDER = tuple(COLOR_MAP)


def _frame_key(path):
    match = re.fullmatch(r"MD-gtoa-(\d+)\.vasp", path.name, flags=re.IGNORECASE)
    if match:
        return 0, int(match[1]), path.name
    natural = [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", path.name)]
    return 1, natural, path.name


def list_structure_files(source):
    if source.is_file():
        if source.suffix.lower() == ".vasp":
            return [source]
        raise ValueError(f"{source}: expected a .vasp file")
    paths = sorted(
        (path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".vasp"),
        key=_frame_key,
    )
    if not paths:
        raise FileNotFoundError(f"{source}: no .vasp files found")
    return paths


@dataclass(frozen=True)
class SitePhase:
    atom_index: int
    element: str
    phase: str
    adj_shift: float | None = None
    cqt_abs: float | None = None
    coordination: int | None = None
    eta_bin: int | None = None


@dataclass
class PhaseFrame:
    structure: Structure
    sites: list[SitePhase]

    def groups(self):
        coordinates = {phase: [] for phase in PHASE_ORDER}
        for site in self.sites:
            coordinates[site.phase].append(self.structure[site.atom_index - 1].coords)
        return {phase: np.asarray(points, dtype=float).reshape(-1, 3) for phase, points in coordinates.items()}


class PhaseAnalyzer:
    def __init__(self, assets_dir):
        regression_dir = assets_dir / "temstorage" / "test"
        eta_dir = assets_dir / "save_model"
        self.cs_model_path = regression_dir / "cs.pickle"
        self.cq_model_path = regression_dir / "cq_2.joblib"
        self.cs_scaler_path = regression_dir / "soap_search2-2-9-8-train1.csv"
        self.cq_scaler_path = regression_dir / "soap_search2-4-7-3-train1.csv"
        self.eta_paths = {coord: eta_dir / name for coord, (_, name) in ETA_MODELS.items()}
        self.asset_paths = [
            self.cs_model_path, self.cq_model_path, self.cs_scaler_path, self.cq_scaler_path,
            *self.eta_paths.values(),
        ]
        for path in self.asset_paths:
            if not path.is_file():
                raise FileNotFoundError(f"missing phase analysis input: {path}")

        self.calculators = {
            spec: SOAP(r_cut=spec[0], n_max=spec[1], l_max=spec[2], species=["Al", "O"], periodic=True)
            for spec in (CS_SOAP, CQ_SOAP, *(spec for spec, _ in ETA_MODELS.values()))
        }
        with self.cs_model_path.open("rb") as stream:
            self.cs_model = pickle.load(stream)
        self.cq_model = joblib.load(self.cq_model_path)
        self.cs_scaler = self._scaler(self.cs_scaler_path, CS_SOAP)
        self.cq_scaler = self._scaler(self.cq_scaler_path, CQ_SOAP)
        self.eta_models = {}
        for coord, path in self.eta_paths.items():
            bundle = joblib.load(path)
            columns = bundle["feature_cols"]
            width = self.calculators[ETA_MODELS[coord][0]].get_number_of_features()
            if len(columns) != width:
                raise ValueError(f"{path}: expected {width} SOAP features, found {len(columns)}")
            self.eta_models[coord] = (bundle["model"], list(columns))

    def _scaler(self, path, spec):
        table = pd.read_csv(path)
        # The regressors expect SOAP features starting at column index 9.
        features = table.iloc[:, 9:].to_numpy()
        width = self.calculators[spec].get_number_of_features()
        if features.shape[1] != width:
            raise ValueError(f"{path}: expected {width} SOAP features, found {features.shape[1]}")
        return StandardScaler().fit(features)

    def analyze(self, path: Path) -> PhaseFrame:
        structure = Structure.from_file(path)
        atoms = read(path, format="vasp")
        symbols = atoms.get_chemical_symbols()
        if symbols != [site.specie.symbol for site in structure] or set(symbols).difference({"Al", "O"}):
            raise ValueError(f"{path}: expected matching Al and O sites in the VASP structure")
        al_indices = [index for index, symbol in enumerate(symbols) if symbol == "Al"]
        al_sites = self._analyze_al(atoms, al_indices)
        sites = [al_sites[index] if symbol == "Al" else SitePhase(index + 1, "O", "O")
                 for index, symbol in enumerate(symbols)]
        return PhaseFrame(structure, sites)

    def _analyze_al(self, atoms, al_indices):
        if not al_indices:
            return {}
        cs_vectors = self.calculators[CS_SOAP].create(atoms, centers=al_indices)
        cq_vectors = self.calculators[CQ_SOAP].create(atoms, centers=al_indices)
        shifts = np.asarray(self.cs_model.predict(self.cs_scaler.transform(cs_vectors))).ravel()
        couplings = np.asarray(self.cq_model.predict(self.cq_scaler.transform(cq_vectors))).ravel()
        coordinations = [coordination_value(shift) for shift in shifts]
        eta_by_site = {}
        for coord, (spec, _) in ETA_MODELS.items():
            positions = [pos for pos, value in enumerate(coordinations) if value == coord]
            if positions:
                model, columns = self.eta_models[coord]
                vectors = self.calculators[spec].create(atoms, centers=[al_indices[pos] for pos in positions])
                labels = model.predict(pd.DataFrame(vectors, columns=columns))
                eta_by_site.update(zip(positions, map(int, labels), strict=True))

        sites = {}
        for pos, (index, shift, coupling, coord) in enumerate(zip(al_indices, shifts, couplings, coordinations,
                                                                 strict=True)):
            eta_bin = eta_by_site.get(pos)
            matches = identify_2d(shift, coupling, coord, eta_bin, n=500)["XY"]
            if len(matches) == 1:
                phase = f"al{coord}_{matches[0].lower()}"
            else:
                phase = "Al_other" if matches else "Al_other2"
            sites[index] = SitePhase(index + 1, "Al", phase, float(shift), float(coupling), coord, eta_bin)
        return sites
