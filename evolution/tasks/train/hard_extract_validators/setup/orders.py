import re


def create_order(contact_email, quantity):
    if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[a-z]{2,}', contact_email.lower()):
        raise ValueError('invalid email')
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        raise ValueError('quantity must be a positive int')
    return {'contact': contact_email.lower(), 'quantity': quantity}
