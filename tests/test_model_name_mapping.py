from pinc.reporting.model_names import display_model_name


def test_display_model_name_pinc():
    assert display_model_name("pinc") == "PINC"
    assert display_model_name("pinc_model") == "PINC"
    assert display_model_name("random") == "Random insertion"
    assert display_model_name("link_prediction") == "Link-prediction expansion"
