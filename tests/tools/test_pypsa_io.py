"""Regression tests for generator metadata in the CSV export."""

from types import SimpleNamespace

import pandas as pd
import pytest

# Import the core first, as in the other Ding0 tests, to initialize its modules.
from ding0.core import NetworkDing0  # noqa: F401
from ding0.core.network import GeneratorDing0, GeneratorFluctuatingDing0
from ding0.tools.pypsa_io import (
    append_generators_df,
    initialize_component_dataframes,
)


def test_initialize_generator_metadata_columns():
    """Keep optional metadata columns even if no generators are appended."""
    _, generators, _, _, _ = initialize_component_dataframes()

    assert generators.empty
    assert {'source_id', 'building_id'} <= set(generators.columns)


@pytest.mark.parametrize('generator_class', [
    GeneratorDing0,
    GeneratorFluctuatingDing0,
])
def test_generator_metadata_csv_roundtrip(generator_class, tmp_path):
    """Export assigned and unassigned IDs for both generator classes."""
    mv_grid = SimpleNamespace(id_db=1)
    assigned = generator_class(
        id_db=1,
        mv_grid=mv_grid,
        capacity=100.0,
        type='solar',
        subtype='pv_rooftop',
        building_id=12345,
        gens_id='SEE000000000001',
    )
    unassigned = generator_class(
        id_db=2,
        mv_grid=mv_grid,
        capacity=200.0,
        type='wind',
        subtype='wind_onshore',
    )
    assert unassigned.building_id is None
    assert unassigned.gens_id is None

    _, generators, _, _, _ = initialize_component_dataframes()
    for generator in (assigned, unassigned):
        generators = append_generators_df(generators, generator)

    generators = generators.set_index('name')
    destination = tmp_path / 'generators.csv'
    generators.to_csv(destination)
    restored = pd.read_csv(destination, index_col=0)

    assert restored.index.tolist() == [repr(assigned), repr(unassigned)]
    assert restored.loc[repr(assigned), 'building_id'] == 12345
    assert restored.loc[repr(assigned), 'source_id'] == 'SEE000000000001'
    assert pd.isna(restored.loc[repr(unassigned), 'building_id'])
    assert pd.isna(restored.loc[repr(unassigned), 'source_id'])
