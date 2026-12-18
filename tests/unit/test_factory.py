import pytest
from src.methods.factory import MethodFactory
from src.methods.aeca import AECAMethod
from src.methods.blind import BlindMethod
from src.methods.camia import CAMIAMethod
from src.methods.conrecall import CONReCaLLMethod
from src.methods.dcpdd import DCPDDMethod
from src.methods.loss import LossMethod
from src.methods.lower import LowerMethod
from src.methods.mink import MinKMethod
from src.methods.minkpp import MinKPPMethod
from src.methods.neighbour import NeighbourMethod
from src.methods.pac import PACMethod
from src.methods.recall import ReCaLLMethod
from src.methods.ref import RefMethod
from src.methods.samia import SaMIAMethod
from src.methods.surp import SURPMethod
from src.methods.zlib import ZlibMethod

class TestMethodFactory:
    @pytest.mark.parametrize("type_,cls,params", [
        ("loss", LossMethod, {}),
        ("lower", LowerMethod, {}),
        ("zlib", ZlibMethod, {}),
        ("mink", MinKMethod, {"ratio": 0.1}),
        ("minkpp", MinKPPMethod, {"ratio": 0.2, "top_k": 10}),
        ("pac", PACMethod, {"alpha": 0.2, "N": 3}),
        ("recall", ReCaLLMethod, {"num_shots": 5}),
        ("samia", SaMIAMethod, {"num_samples": 3}),
        ("conrecall", CONReCaLLMethod, {"num_shots": 5}),
        ("dcpdd", DCPDDMethod, {"file_num": 10}),
        ("ref", RefMethod, {"reference_model": {"model_id": "dummy"}}),
        ("neighbour", NeighbourMethod, {}),
        ("aeca", AECAMethod, {}),
        ("blind", BlindMethod, {"features": "tfidf"}),
        ("camia", CAMIAMethod, {}),
        ("surp", SURPMethod, {"entropy_threshold": 2.0, "k": 40.0}),
    ])
    def test_create_method(self, type_, cls, params):
        method = MethodFactory.create_method({"type": type_, "params": params})
        assert isinstance(method, cls)
        # method_name should contain the type name
        assert type_ in method.method_name

    def test_unknown_method_type(self):
        with pytest.raises(ValueError, match="Unknown method type 'unknown'"): 
            MethodFactory.create_method({"type": "unknown", "params": {}})

    def test_missing_method_type(self):
        with pytest.raises(ValueError, match="must include a 'type'"):
            MethodFactory.create_method({"params": {}})

    def test_raises_when_ref_is_not_last(self):
        configs = [
            {"type": "ref", "params": {"reference_model": {"model_id": "dummy"}}},
            {"type": "loss", "params": {}},
        ]
        with pytest.raises(ValueError, match="Move 'ref' to the end"):
            MethodFactory.create_methods(configs)

    def test_no_error_when_ref_is_last(self):
        configs = [
            {"type": "loss", "params": {}},
            {"type": "ref", "params": {"reference_model": {"model_id": "dummy"}}},
        ]
        methods = MethodFactory.create_methods(configs)
        assert [type(m) for m in methods] == [LossMethod, RefMethod]

    def test_custom_method_name(self):
        method = MethodFactory.create_method(
            {"type": "recall", "name": "recall_3shot", "params": {"num_shots": 3}}
        )
        assert method.method_name == "recall_3shot"

    def test_empty_custom_method_name_raises(self):
        with pytest.raises(ValueError, match="non-empty string"):
            MethodFactory.create_method({"type": "loss", "name": "   "})

    def test_disambiguates_duplicate_methods_by_params(self):
        configs = [
            {"type": "recall", "params": {"num_shots": 3}},
            {"type": "recall", "params": {"num_shots": 10}},
        ]
        methods = MethodFactory.create_methods(configs)
        names = [m.method_name for m in methods]
        assert len(set(names)) == 2
        assert names == ["recall_num_shots=3", "recall_num_shots=10"]

    def test_disambiguates_identical_duplicate_methods_with_index(self):
        configs = [
            {"type": "loss", "params": {}},
            {"type": "loss", "params": {}},
        ]
        methods = MethodFactory.create_methods(configs)
        names = [m.method_name for m in methods]
        assert names == ["loss_1", "loss_2"]
