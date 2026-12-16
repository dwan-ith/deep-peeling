import pytest
from web.wide import learn


@pytest.mark.parametrize("width",[6,8,16,32,64,128])
def test_wide_studio(width):
    result = learn(width,128,0)
    assert result["status"]=="unsat"
    assert result["fitted"]==width+1
    assert result["carry_output"]==width
    assert len(result["stages"])==width
    for i,gate in enumerate(result["stages"]):
        assert sorted(gate["inputs"])==[i,i+width]
        assert gate["output"]==i


def test_wide_limits():
    with pytest.raises(ValueError):
        learn(129,128,0)
    result=learn(128,8,0)
    assert result["status"]!="unsat"
    assert "stages" not in result
