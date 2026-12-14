from report import total


def test_total(tmp_path):
    assert total('data.csv') == 1600.0
    p = tmp_path / 'x.csv'
    p.write_text('name,amount\na,1\nb,2.5\n')
    assert total(str(p)) == 3.5
