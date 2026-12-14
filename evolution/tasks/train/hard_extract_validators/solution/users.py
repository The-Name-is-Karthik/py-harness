from validators import validate_email, validate_positive_int


def create_user(email, age):
    return {'email': validate_email(email), 'age': validate_positive_int(age, 'age')}
