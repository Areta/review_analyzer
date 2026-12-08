from t import merge_duplicates, merge_records, is_valid_order, sum_by_country

def test_later_valid_duplicate_wins():
    data = [
        {"order_id": 3, "customer": "Ivan", "amount": 80.0, "country": "UA"},
        {"order_id": 3, "customer": "Ivan", "amount": 90.0, "country": "UA"},
    ]
    result = merge_duplicates(data)
    assert len(result) == 1
    assert result[0]["amount"] == 90.0
    
def test_none_does_not_overwrite_existing_value():
    data = [
        {"order_id": 2, "customer": "Anna", "amount": None, "country": "PL"},
        {"order_id": 2, "customer": None, "amount": 45.0, "country": "PL"},
    ]
    result = merge_duplicates(data)
    assert result[0]["customer"] == "Anna"
    assert result[0]["amount"] == 45.0