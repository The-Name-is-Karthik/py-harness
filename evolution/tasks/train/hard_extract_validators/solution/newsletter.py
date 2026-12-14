from validators import validate_email, validate_positive_int


def subscribe(email, frequency_days):
    return {
        'email': validate_email(email),
        'every': validate_positive_int(frequency_days, 'frequency_days'),
    }
