import re


def create_user(email, age):
    if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[a-z]{2,}', email.lower()):
        raise ValueError('invalid email')
    if not isinstance(age, int) or isinstance(age, bool) or age <= 0:
        raise ValueError('age must be a positive int')
    return {'email': email.lower(), 'age': age}
