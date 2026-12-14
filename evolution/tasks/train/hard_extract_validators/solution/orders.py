from validators import validate_email, validate_positive_int


def create_order(contact_email, quantity):
    return {
        'contact': validate_email(contact_email),
        'quantity': validate_positive_int(quantity, 'quantity'),
    }
