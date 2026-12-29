import networkx as nx
import pandas as pd

from ding0.grid.lv_grid.build_grid_on_osm_ways import (
    check_voltage_drop_in_feeder,
)


def test_voltage_drop_converts_inductance_to_reactance():
    feeder = nx.Graph()
    feeder.add_edge(0, 1, length=1000)
    feeder.nodes[0]["load"] = 0
    feeder.nodes[1]["load"] = 30000
    cable_type = pd.Series({"R_per_km": 0.0, "L_per_km": 0.25})
    config = {
        "v_nom": 0.4,
        "v_diff_max": 0.03,
        "cos_phi_load": 0.6,
        "cos_phi_load_mode": "inductive",
    }
    # X = 2*pi*50*0.25e-3 = 0.079 ohm/km, so this feeder is not.
    # critical. Using L itself (0.25) as X would flag it critical.
    assert check_voltage_drop_in_feeder(feeder, [1], cable_type, config) is False
