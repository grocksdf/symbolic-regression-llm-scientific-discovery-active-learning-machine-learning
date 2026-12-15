import copy
import pytest
from scripts.structured_prompt_codec import pack_row_tables,unpack_row_tables


def test_exact_roundtrip_without_numeric_rounding_or_row_selection():
    value={'examples':[{'long_axis_name':i,'precise_value':1.2345678901234567+i/1000,
                       'nested':{'signal':[True,None,-0.0]}} for i in range(32)]}
    original=copy.deepcopy(value)
    packed=pack_row_tables(value)
    assert unpack_row_tables(packed)==original and value==original
    assert len(unpack_row_tables(packed)['examples'])==32


def test_reserved_keys_do_not_silently_reinterpret_data():
    with pytest.raises(ValueError):pack_row_tables({'$columns':['x'],'$rows':[[1]]})


def test_nonuniform_lists_are_preserved():
    value=[{'a':1},{'b':2}]
    assert unpack_row_tables(pack_row_tables(value))==value
