online_db = {}

def push_features(customer_id,data): online_db[customer_id] = data
def get_features(customer_id): return online_db.get(customer_id, "Not Found")