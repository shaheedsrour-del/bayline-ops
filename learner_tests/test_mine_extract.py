import pytest

from bayline.assist.extract import ParseError, parse_extraction


@pytest.mark.parametrize("raw", [
    '{"primary_topic": "delay", "topics": "delay", "tracking_numbers": []}',
    '{"primary_topic": "delay", "topics": ["delay"], "tracking_numbers": [123]}',
    '{"topics": [], "tracking_numbers": []}',
])
def test_wrong_shapes_raise_parse_error(raw):
    with pytest.raises(ParseError):
        parse_extraction(raw)