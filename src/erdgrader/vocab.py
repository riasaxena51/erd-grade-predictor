"""Words used to make up ERDs for training. Plain lowercase words, the way students label diagrams."""

ENTITIES = {
    "airline": ["code", "name", "rating", "country"],
    "flight": ["number", "origin", "destination", "departure", "arrival"],
    "passenger": ["passport", "name", "email", "phone", "birthdate"],
    "ticket": ["seat", "price", "class", "status"],
    "student": ["sid", "name", "major", "gpa", "email", "year"],
    "course": ["cid", "title", "credits", "level"],
    "instructor": ["iid", "name", "office", "salary"],
    "department": ["dno", "dname", "budget", "building"],
    "employee": ["ssn", "name", "salary", "address", "phone"],
    "project": ["pno", "pname", "location", "deadline"],
    "dependent": ["dname", "relation", "birthdate", "sex"],
    "customer": ["cid", "name", "email", "address", "phone"],
    "order": ["oid", "date", "total", "status"],
    "product": ["sku", "name", "price", "weight", "stock"],
    "supplier": ["sid", "name", "city", "rating"],
    "library": ["lid", "name", "city"],
    "book": ["isbn", "title", "author", "year", "pages"],
    "member": ["mid", "name", "joined", "email"],
    "loan": ["number", "due", "returned"],
    "hotel": ["hid", "name", "stars", "city"],
    "room": ["number", "type", "rate", "floor"],
    "guest": ["gid", "name", "phone", "email"],
    "doctor": ["did", "name", "specialty", "phone"],
    "patient": ["pid", "name", "insurance", "birthdate"],
    "visit": ["vno", "date", "reason"],
    "team": ["tid", "name", "city", "coach"],
    "player": ["pid", "name", "position", "number"],
    "game": ["gid", "date", "score", "venue"],
    "account": ["accno", "balance", "type", "opened"],
    "branch": ["bid", "city", "assets"],
    "payment": ["pno", "amount", "date", "method"],
    "vehicle": ["vin", "make", "model", "year"],
    "driver": ["license", "name", "phone"],
    "route": ["rid", "start", "end", "distance"],
}

RELATIONSHIPS = [
    "has", "takes", "teaches", "enrolls", "works", "manages", "owns", "places", "contains",
    "supplies", "borrows", "books", "operates", "treats", "plays", "drives", "follows",
    "holds", "assigned", "belongs", "reserves", "pays", "offers", "employs", "visits",
]

REL_ATTRS = ["date", "since", "hours", "grade", "quantity", "role", "price", "seat", "fee", "notes", "start", "amount"]
