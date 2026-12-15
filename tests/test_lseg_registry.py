from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_lseg_quote_registry import normalize_registry


def test_preserve_distinct_venues_same_security():
    d=pd.DataFrame({'RIC':['X.N','X.O'],'PermID':['10','11'],'InstrumentPermID':['20','20'],'IssueISIN':['USX','USX']})
    r=normalize_registry([d])
    assert len(r)==2 and r.instrument_permid.nunique()==1
    assert r.quote_permid.nunique()==2


def test_issuer_id_not_security_id():
    with pytest.raises(ValueError,match='InstrumentPermID'):
        normalize_registry([pd.DataFrame({'RIC':['X.N'],'PermID':['10'],'IssuerOAPermID':['20'],'IssueISIN':['USX']})])


def test_conflicting_quote_mapping_rejected():
    d=pd.DataFrame({'RIC':['X.N','X.N'],'PermID':['10','11'],'InstrumentPermID':['20','21'],'IssueISIN':['USX','USY']})
    with pytest.raises(ValueError,match='Conflicting'):
        normalize_registry([d])
