# modified get_flights.py

import os
import re
from dotenv import load_dotenv
from serpapi import GoogleSearch
from langchain_core.tools import tool

load_dotenv()

# ----------------- Constants -----------------
AIRLINE_MAP = {
    "air india": "AI",
    "indigo": "6E",
    "spicejet": "SG",
    "goair": "G8",
    "vistara": "UK",
    "air asia": "I5",
    "akasa": "QP",
    "air india express": "IX",
    "alliance air": "9I",
    "star air": "S5",
    "flybig": "S9",
    "indiaone air": "I7",
    "fly91": "IC",
}

ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}

# ----------------- Helpers -----------------
def normalize_price(value):
    if not value:
        return None
    cleaned = re.sub(r"[^\d]", "", str(value))
    return cleaned if cleaned.isdigit() else None

def map_airlines(user_input):
    if not user_input:
        return None
    raw = str(user_input).lower().strip()
    if any(tok in raw for tok in ANY_TOKENS):
        return None
    airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
    codes = []
    for a in airlines:
        if len(a) <= 3 and a.isalpha():
            codes.append(a.upper())
        elif a in AIRLINE_MAP:
            codes.append(AIRLINE_MAP[a])
        else:
            for k, v in AIRLINE_MAP.items():
                if k.replace(" ", "") in a.replace(" ", ""):
                    codes.append(v)
                    break
    return ",".join(set(codes)) if codes else None

def is_flight_under_budget(flight, max_price):
    if not max_price:
        return True
    cleaned_max_price = normalize_price(max_price)
    if not cleaned_max_price:
        return True

    price_obj = flight.get("price", {})
    price_amount = price_obj.get("amount") if isinstance(price_obj, dict) else flight.get("price_amount")

    if price_amount:
        try:
            return int(str(price_amount).replace(",", "")) <= int(cleaned_max_price)
        except Exception:
            return True
    return True

def safe_get_token(flight, token_type="departure"):
    if token_type == "departure":
        return flight.get("departure_token")
    elif token_type == "booking":
        return flight.get("booking_token")
    return None

# ----------------- Core Fetch Logic -----------------
def get_flights(departure_id, arrival_id, departure_date, return_date=None, trip_type=2, max_price=None, include_airlines=None):
    try:
        trip_type = int(trip_type or 2)
    except Exception:
        trip_type = 2

    params = {
        "api_key": os.getenv("SERPAPI_API_KEY"),
        "engine": os.getenv("SEARCH_ENGINE"),
        "hl": os.getenv("LANGUAGE"),
        "gl": os.getenv("COUNTRY"),
        "currency": os.getenv("CURRENCY"),
        "no_cache": True,
        "departure_id": departure_id,
        "arrival_id": arrival_id,
        "outbound_date": departure_date,
        "type": str(trip_type),
        "show_hidden": "true",
        "deep_search": "true",
    }

    if trip_type == 1 and return_date:
        params["return_date"] = return_date

    mapped = map_airlines(include_airlines)
    if mapped:
        params["include_airlines"] = mapped

    cleaned = normalize_price(max_price)
    if cleaned:
        params["max_price"] = cleaned

    print("🔎 [DEBUG] Fetching outbound flights:", params)
    search = GoogleSearch(params)
    results = search.get_dict()

    best = results.get("best_flights", [])
    other = results.get("other_flights", [])
    outbound_flights = best + other
    print(f"🛫 [DEBUG] Outbound flights found: {len(outbound_flights)}")

    # Round-trip: fetch return flights if needed
    if trip_type == 1 and outbound_flights:
        dep_token = safe_get_token(outbound_flights[0], "departure")
        if dep_token:
            print("🪶 [INFO] Fetching return flights using departure_token:", dep_token)
            return_params = {
                "api_key": os.getenv("SERPAPI_API_KEY"),
                "engine": os.getenv("SEARCH_ENGINE"),
                "departure_token": dep_token,
                "type": "1",
                "no_cache": True,
                "show_hidden": "true",
                "deep_search": "true",
            }
            return_search = GoogleSearch(return_params)
            ret_results = return_search.get_dict()
            ret_best = ret_results.get("best_flights", [])
            ret_other = ret_results.get("other_flights", [])
            return_flights = ret_best + ret_other
            print(f"🛬 [DEBUG] Return flights found: {len(return_flights)}")
            return {"outbound": outbound_flights, "return": return_flights}

    return outbound_flights

def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
    try:
        params = {
            "api_key": os.getenv("SERPAPI_API_KEY"),
            "engine": os.getenv("SEARCH_ENGINE"),
            "hl": os.getenv("LANGUAGE"),
            "gl": os.getenv("COUNTRY"),
            "currency": os.getenv("CURRENCY"),
            "type": "2",
            "no_cache": True,
            "departure_id": departure_id,
            "arrival_id": arrival_id,
            "outbound_date": departure_date,
            "booking_token": booking_token,
            "show_hidden": "true",
            "deep_search": "true",
        }
        print("📦 [DEBUG] Fetching booking options:", params)
        search = GoogleSearch(params)
        return search.get_dict()
    except Exception as e:
        print(f"❌ Booking fetch failed: {e}")
        return None

# ----------------- Aggregator Tool -----------------
@tool("get_flight_with_aggregator", description="Fetch and enrich one-way or round-trip flight data with booking options.")
def get_flight_with_aggregator(
    departure_id: str,
    arrival_id: str,
    departure_date: str,
    return_date: str | None = None,
    include_airlines: str | None = None,
    max_price: str | None = None,
    trip_type: int | None = 2
):
    print("🚀 [INFO] Running get_flight_with_aggregator")

    try:
        trip_type = int(trip_type or 2)
    except Exception:
        trip_type = 2

    # Fetch flights
    all_flights = get_flights(departure_id, arrival_id, departure_date, return_date, trip_type, max_price, include_airlines)

    # Separate outbound and return if needed
    if isinstance(all_flights, dict):
        outbound_list = all_flights.get("outbound", [])
        return_list = all_flights.get("return", [])
    else:
        outbound_list = all_flights
        return_list = []

    # Filter by budget
    filtered = [f for f in outbound_list if is_flight_under_budget(f, max_price)]
    print(f"🔎 [DEBUG] Filtered {len(outbound_list)} → {len(filtered)} under budget")

    # Enrich with booking options
    enriched_flights = []
    api_calls = 0

    for flight in filtered:
        token = safe_get_token(flight, "booking")
        if not token:
            continue
        api_calls += 1
        print(f"📞 [DEBUG] Booking call #{api_calls} → {token[:10]}")

        booking_data = fetch_booking_options(token, departure_date, departure_id, arrival_id)
        if not booking_data:
            continue

        selected = booking_data.get("selected_flights", [])
        booking_opts = booking_data.get("booking_options", [])
        flight_obj = []
        if selected and isinstance(selected, list):
            first = selected[0]
            if isinstance(first, dict) and first.get("flights"):
                flight_obj = first["flights"]

        enriched_flights.append({
            "flight_data": flight_obj,
            "booking_options": booking_opts,
        })

    print(f"✅ [INFO] Completed {api_calls} booking API calls.")

    # Return the list of enriched flights
    return enriched_flights

# get_flights.py
#returns some json for all 3 filters
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# AIRLINE_MAP = {
#     "air india": "AI",
#     "indigo": "6E",
#     "spicejet": "SG",
#     "goair": "G8",
#     "vistara": "UK",
#     "air asia": "I5",
#     "akasa": "QP",
#     "air india express": "IX",
#     "alliance air": "9I",
#     "star air": "S5",
#     "flybig": "S9",
#     "indiaone air": "I7",
#     "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# # ----------------- Helpers -----------------

# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(tok in raw for tok in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max_price = normalize_price(max_price)
#     if not cleaned_max_price:
#         return True

#     price_amount = None
#     price_obj = flight.get("price", {})
#     if isinstance(price_obj, dict):
#         price_amount = price_obj.get("amount")
#     if price_amount is None:
#         price_amount = flight.get("price_amount")

#     if price_amount:
#         try:
#             price_int = int(str(price_amount).replace(",", ""))
#             return price_int <= int(cleaned_max_price)
#         except Exception:
#             return True
#     return True


# def safe_get_token(flight: dict, token_type: str = "departure") -> str | None:
#     """
#     Enforce correct token usage.
#     token_type: "departure" or "booking"
#     """
#     if token_type == "departure":
#         return flight.get("departure_token")
#     elif token_type == "booking":
#         return flight.get("booking_token")
#     else:
#         raise ValueError(f"Unknown token_type={token_type}")


# def validate_flight_request(departure_id, arrival_id, departure_date, return_date, trip_type):
#     errors = []
#     if not departure_id or not arrival_id:
#         errors.append("Missing departure or arrival airport code")
#     if not departure_date:
#         errors.append("Missing outbound date")
#     if trip_type == 1 and not return_date:
#         errors.append("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         errors.append("One-way trip should not include return_date")

#     if errors:
#         raise ValueError(f"Invalid flight request: {errors}")


# def sanitize_flight_request(request: dict) -> dict:
#     """
#     Validate and sanitize flight request params before calling get_flight_with_aggregator.
#     Ensures schema alignment and prevents silent mismatches.
#     """
#     departure_id = request.get("departure_id")
#     arrival_id = request.get("arrival_id")
#     departure_date = request.get("departure_date")
#     return_date = request.get("return_date")
#     trip_type = request.get("trip_type", 1)  # default round trip if not specified
#     include_airlines = request.get("include_airlines")
#     max_price = request.get("max_price")

#     # ✅ Normalize trip_type
#     try:
#         trip_type = int(trip_type)
#     except Exception:
#         trip_type = 1
#     if trip_type not in (1, 2):
#         print(f"⚠️ [WARN] Invalid trip_type={trip_type}, defaulting to 1")
#         trip_type = 1

#     # ✅ Validate required fields
#     errors = []
#     if not departure_id:
#         errors.append("Missing departure_id")
#     if not arrival_id:
#         errors.append("Missing arrival_id")
#     if not departure_date:
#         errors.append("Missing departure_date")

#     # ✅ Enforce trip_type vs return_date consistency
#     if trip_type == 1 and not return_date:
#         errors.append("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date. Ignoring return_date.")
#         return_date = None

#     if errors:
#         raise ValueError(f"Invalid flight request: {errors}")

#     return {
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "departure_date": departure_date,
#         "return_date": return_date,
#         "trip_type": trip_type,
#         "include_airlines": include_airlines,
#         "max_price": max_price,
#     }


# # ----------------- Core Flight Logic -----------------

# @tool("get_flight_with_aggregator", description="Fetch flights dynamically from SerpAPI for one-way or round-trip queries.")
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     return_date: str | None = None,
#     include_airlines: str | None = None,
#     max_price: str | None = None,
#     trip_type: int | None = None
# ):
#     """
#     Retrieve live flight data from SerpAPI.

#     Args:
#         departure_id (str): IATA code of the departure airport.
#         arrival_id (str): IATA code of the arrival airport.
#         departure_date (str): Outbound date (YYYY-MM-DD).
#         return_date (str | None): Return date (required for round trip).
#         include_airlines (str | None): Comma-separated airline codes or names.
#         max_price (str | None): Maximum price filter in INR.
#         trip_type (int | None): 1 for round trip, 2 for one way.

#     Returns:
#         list or dict: Structured flight data including booking details.
#     """
#     print("🚀 [INFO] Running get_flight_with_aggregator")

#     # ✅ Normalize trip_type (1=round trip, 2=one way)
#     try:
#         trip_type = int(trip_type or 1)
#     except Exception:
#         trip_type = 1
#     if trip_type == 1 and not return_date:
#         raise ValueError("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date — ignoring.")
#         return_date = None
#     print(f"[DEBUG] trip_type={trip_type}, return_date={repr(return_date)}")

#     # ✅ Validate basic input
#     if not departure_id or not arrival_id:
#         raise ValueError("Missing airport code(s)")
#     if not departure_date:
#         raise ValueError("Missing departure_date")
#     if trip_type == 1 and not return_date:
#         raise ValueError("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date — ignoring.")
#         return_date = None

#     # ✅ Build SerpAPI params
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#         "type": str(trip_type),
#         "no_cache": True,
#         "show_hidden": "true",
#         "deep_search": "true",
#     }

#     if trip_type == 1:
#         params["return_date"] = return_date

#     if include_airlines:
#         mapped = map_airlines(include_airlines)
#         if mapped:
#             params["include_airlines"] = mapped
#     if max_price:
#         cleaned = normalize_price(max_price)
#         if cleaned:
#             params["max_price"] = cleaned

#     print("🔎 [DEBUG] Outbound Search Params:", params)
#     search = GoogleSearch(params)
#     results = search.get_dict()
#     print("🔍 [DEBUG] Raw SerpAPI keys:", list(results.keys()))

#     best_flights = results.get("best_flights", [])
#     other_flights = results.get("other_flights", [])
#     outbound_flights = best_flights + other_flights
#     print(f"🛫 [DEBUG] Outbound flights found: {len(outbound_flights)}")

#     # ✅ Handle round-trip return segment
#     if trip_type == 1 and outbound_flights:
#         departure_token = safe_get_token(outbound_flights[0], "departure")
#         if not departure_token:
#             print("⚠️ [WARN] No departure_token found. Skipping return leg.")
#             return outbound_flights

#         print("🪶 [INFO] Fetching return flights using departure_token:", departure_token)
#         return_params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "departure_token": departure_token,
#             "type": "1",
#             "no_cache": True,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         return_search = GoogleSearch(return_params)
#         return_results = return_search.get_dict()
#         return_flights = return_results.get("best_flights", []) + return_results.get("other_flights", [])

#         print(f"🛬 [DEBUG] Return flights found: {len(return_flights)}")

#         # 🧠 FIX: Always return outbound even if return is empty
#         if not return_flights:
#             print("⚠️ [WARN] No return flights found — returning only outbound results.")
#             return outbound_flights

#         return {"outbound": outbound_flights, "return": return_flights}


#this one works with round trips and price and airlines but doesn't show any results (OEOEO)
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# AIRLINE_MAP = {
#     "air india": "AI",
#     "indigo": "6E",
#     "spicejet": "SG",
#     "goair": "G8",
#     "vistara": "UK",
#     "air asia": "I5",
#     "akasa": "QP",
#     "air india express": "IX",
#     "alliance air": "9I",
#     "star air": "S5",
#     "flybig": "S9",
#     "indiaone air": "I7",
#     "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# # ----------------- Helpers -----------------

# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(tok in raw for tok in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max_price = normalize_price(max_price)
#     if not cleaned_max_price:
#         return True

#     price_amount = None
#     price_obj = flight.get("price", {})
#     if isinstance(price_obj, dict):
#         price_amount = price_obj.get("amount")
#     if price_amount is None:
#         price_amount = flight.get("price_amount")

#     if price_amount:
#         try:
#             price_int = int(str(price_amount).replace(",", ""))
#             return price_int <= int(cleaned_max_price)
#         except Exception:
#             return True
#     return True


# def safe_get_token(flight: dict, token_type: str = "departure") -> str | None:
#     """
#     Enforce correct token usage.
#     token_type: "departure" or "booking"
#     """
#     if token_type == "departure":
#         return flight.get("departure_token")
#     elif token_type == "booking":
#         return flight.get("booking_token")
#     else:
#         raise ValueError(f"Unknown token_type={token_type}")


# def validate_flight_request(departure_id, arrival_id, departure_date, return_date, trip_type):
#     errors = []
#     if not departure_id or not arrival_id:
#         errors.append("Missing departure or arrival airport code")
#     if not departure_date:
#         errors.append("Missing outbound date")
#     if trip_type == 1 and not return_date:
#         errors.append("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         errors.append("One-way trip should not include return_date")

#     if errors:
#         raise ValueError(f"Invalid flight request: {errors}")


# def sanitize_flight_request(request: dict) -> dict:
#     """
#     Validate and sanitize flight request params before calling get_flight_with_aggregator.
#     Ensures schema alignment and prevents silent mismatches.
#     """
#     departure_id = request.get("departure_id")
#     arrival_id = request.get("arrival_id")
#     departure_date = request.get("departure_date")
#     return_date = request.get("return_date")
#     trip_type = request.get("trip_type", 1)  # default round trip if not specified
#     include_airlines = request.get("include_airlines")
#     max_price = request.get("max_price")

#     # ✅ Normalize trip_type
#     try:
#         trip_type = int(trip_type)
#     except Exception:
#         trip_type = 1
#     if trip_type not in (1, 2):
#         print(f"⚠️ [WARN] Invalid trip_type={trip_type}, defaulting to 1")
#         trip_type = 1

#     # ✅ Validate required fields
#     errors = []
#     if not departure_id:
#         errors.append("Missing departure_id")
#     if not arrival_id:
#         errors.append("Missing arrival_id")
#     if not departure_date:
#         errors.append("Missing departure_date")

#     # ✅ Enforce trip_type vs return_date consistency
#     if trip_type == 1 and not return_date:
#         errors.append("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date. Ignoring return_date.")
#         return_date = None

#     if errors:
#         raise ValueError(f"Invalid flight request: {errors}")

#     return {
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "departure_date": departure_date,
#         "return_date": return_date,
#         "trip_type": trip_type,
#         "include_airlines": include_airlines,
#         "max_price": max_price,
#     }


# # ----------------- Core Flight Logic -----------------

# @tool("get_flight_with_aggregator", description="Fetch flights dynamically from SerpAPI for one-way or round-trip queries.")
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     return_date: str | None = None,
#     include_airlines: str | None = None,
#     max_price: str | None = None,
#     trip_type: int | None = None
# ):
#     """
#     Retrieve live flight data from SerpAPI.

#     Args:
#         departure_id (str): IATA code of the departure airport.
#         arrival_id (str): IATA code of the arrival airport.
#         departure_date (str): Outbound date (YYYY-MM-DD).
#         return_date (str | None): Return date (required for round trip).
#         include_airlines (str | None): Comma-separated airline codes or names.
#         max_price (str | None): Maximum price filter in INR.
#         trip_type (int | None): 1 for round trip, 2 for one way.

#     Returns:
#         list or dict: Structured flight data including booking details.
#     """
#     print("🚀 [INFO] Running get_flight_with_aggregator")

#     # ✅ Normalize trip_type (1=round trip, 2=one way)
#     try:
#         trip_type = int(trip_type or 1)
#     except Exception:
#         trip_type = 1
#     if trip_type == 1 and not return_date:
#         raise ValueError("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date — ignoring.")
#         return_date = None
#     print(f"[DEBUG] trip_type={trip_type}, return_date={repr(return_date)}")

#     # ✅ Validate basic input
#     if not departure_id or not arrival_id:
#         raise ValueError("Missing airport code(s)")
#     if not departure_date:
#         raise ValueError("Missing departure_date")
#     if trip_type == 1 and not return_date:
#         raise ValueError("Round trip requires return_date")
#     if trip_type == 2 and return_date:
#         print("⚠️ [WARN] One-way trip provided with return_date — ignoring.")
#         return_date = None

#     # ✅ Build SerpAPI params
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#         "type": str(trip_type),
#         "no_cache": True,
#         "show_hidden": "true",
#         "deep_search": "true",
#     }

#     if trip_type == 1:
#         params["return_date"] = return_date

#     if include_airlines:
#         mapped = map_airlines(include_airlines)
#         if mapped:
#             params["include_airlines"] = mapped
#     if max_price:
#         cleaned = normalize_price(max_price)
#         if cleaned:
#             params["max_price"] = cleaned

#     print("🔎 [DEBUG] Outbound Search Params:", params)
#     search = GoogleSearch(params)
#     results = search.get_dict()
#     print("🔍 [DEBUG] Raw SerpAPI keys:", list(results.keys()))

#     best_flights = results.get("best_flights", [])
#     other_flights = results.get("other_flights", [])
#     outbound_flights = best_flights + other_flights
#     print(f"🛫 [DEBUG] Outbound flights found: {len(outbound_flights)}")

#     # ✅ Handle round-trip return segment
#     if trip_type == 1 and outbound_flights:
#         departure_token = safe_get_token(outbound_flights[0], "departure")
#         if not departure_token:
#             print("⚠️ [WARN] No departure_token found. Skipping return leg.")
#             return outbound_flights

#         print("🪶 [INFO] Fetching return flights using departure_token:", departure_token)
#         return_params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "departure_token": departure_token,
#             "type": "1",
#             "no_cache": True,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         return_search = GoogleSearch(return_params)
#         return_results = return_search.get_dict()
#         return_flights = return_results.get("best_flights", []) + return_results.get("other_flights", [])
#         print(f"🛬 [DEBUG] Return flights found: {len(return_flights)}")

#         return {"outbound": outbound_flights, "return": return_flights}

#     return outbound_flights


# 0C0C0
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# AIRLINE_MAP = {
#     "air india": "AI",
#     "indigo": "6E",
#     "spicejet": "SG",
#     "goair": "G8",
#     "vistara": "UK",
#     "air asia": "I5",
#     "akasa": "QP",
#     "air india express": "IX",
#     "alliance air": "9I",
#     "star air": "S5",
#     "flybig": "S9",
#     "indiaone air": "I7",
#     "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(tok in raw for tok in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max_price = normalize_price(max_price)
#     if not cleaned_max_price:
#         return True

#     price_amount = None
#     price_obj = flight.get("price", {})
#     if isinstance(price_obj, dict):
#         price_amount = price_obj.get("amount")
#     if price_amount is None:
#         price_amount = flight.get("price_amount")

#     if price_amount:
#         try:
#             price_int = int(str(price_amount).replace(",", ""))
#             return price_int <= int(cleaned_max_price)
#         except Exception:
#             return True
#     return True


# def get_flights(departure_id, arrival_id, departure_date, max_price=None, include_airlines=None):
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "no_cache": True,
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#     }

#     # SerpAPI’s built-in max price filter
#     if max_price:
#         cleaned = normalize_price(max_price)
#         if cleaned:
#             params["max_price"] = cleaned
#             print(f"🔎 [DEBUG] Using SerpAPI max_price filter: {cleaned}")

#     # ✅ Airline inclusion filter
#     mapped = map_airlines(include_airlines)
#     if mapped:
#         params["include_airlines"] = mapped
#         print(f"✈️ [DEBUG] Filtering for airlines: {mapped}")

#     print("🔎 [DEBUG] Params sent to SerpAPI:", params)

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     best_flights = results.get("best_flights", [])
#     other_flights = results.get("other_flights", [])
#     all_flights = best_flights + other_flights
#     print(f"🔎 [DEBUG] SerpAPI returned {len(all_flights)} flights")
#     return all_flights


# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "hl": os.getenv("LANGUAGE"),
#             "gl": os.getenv("COUNTRY"),
#             "currency": os.getenv("CURRENCY"),
#             "type": os.getenv("FLIGHT_TYPE"),
#             "no_cache": True,
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }
#         print("🔎 [DEBUG] Fetching booking options with:", params)
#         search = GoogleSearch(params)
#         return search.get_dict()
#     except Exception as e:
#         print(f"❌ Error fetching booking options for token {booking_token}: {e}")
#         return None


# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     include_airlines: str = None,
#     max_price: str = None,
# ):
#     print("🚀 [INFO] Running get_flight_with_aggregator")
#     print("   Departure:", departure_id)
#     print("   Arrival:", arrival_id)
#     print("   Date:", departure_date)
#     print("   Max Price:", max_price)
#     print("   Airlines:", include_airlines)

#     processed_max_price = None
#     if max_price:
#         lower = str(max_price).lower().strip()
#         if any(p in lower for p in ["no preference", "no budget", "any price", "unlimited", "no limit"]):
#             processed_max_price = None
#             print("🔓 [INFO] No price limit")
#         else:
#             processed_max_price = max_price

#     # ✅ Pass airline filter to get_flights
#     all_flights = get_flights(departure_id, arrival_id, departure_date, max_price=processed_max_price, include_airlines=include_airlines)

#     filtered = [f for f in all_flights if is_flight_under_budget(f, processed_max_price)]
#     print(f"🔎 [DEBUG] Filtered {len(all_flights)} → {len(filtered)} under budget")

#     enhanced = []
#     api_calls = 0

#     for flight in filtered:
#         token = flight.get("booking_token")
#         if not token:
#             continue

#         api_calls += 1
#         print(f"📞 [DEBUG] Booking call #{api_calls} → {token[:10]}")

#         booking_data = fetch_booking_options(token, departure_date, departure_id, arrival_id)
#         if not booking_data:
#             continue

#         selected = booking_data.get("selected_flights", [])
#         booking_opts = booking_data.get("booking_options", [])

#         flight_obj = []
#         if selected and isinstance(selected, list):
#             first = selected[0]
#             if isinstance(first, dict) and first.get("flights"):
#                 flight_obj = first["flights"]

#         enhanced.append({
#             "flight_data": flight_obj,
#             "booking_options": booking_opts,
#         })

#     print(f"✅ [INFO] Completed {api_calls} booking API calls.")
#     return enhanced

#shows cards with booking options and works with both filter (OCOC)
# import os
# import re
# import json
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# # -----------------------------
# # Airport & Airline Normalization
# # -----------------------------
# AIRPORT_CODE_MAP = {
#     "delhi": "DEL", "new delhi": "DEL", "del": "DEL",
#     "mumbai": "BOM", "bombay": "BOM", "bom": "BOM",
#     "chennai": "MAA", "madras": "MAA",
#     "bangalore": "BLR", "bengaluru": "BLR", "blr": "BLR",
#     "kolkata": "CCU", "calcutta": "CCU",
#     "hyderabad": "HYD", "ahmedabad": "AMD", "pune": "PNQ",
#     "goa": "GOI", "lucknow": "LKO", "srinagar": "SXR", "jaipur": "JAI",
#     "kochi": "COK", "cochin": "COK", "thiruvananthapuram": "TRV",
#     "patna": "PAT", "bhubaneswar": "BBI", "indore": "IDR",
#     "vadodara": "BDQ", "visakhapatnam": "VTZ", "varanasi": "VNS", "guwahati": "GAU",
# }

# AIRLINE_MAP = {
#     "air india": "AI", "indigo": "6E", "spicejet": "SG",
#     "goair": "G8", "vistara": "UK", "air asia": "I5",
#     "akasa": "QP", "air india express": "IX", "alliance air": "9I",
#     "star air": "S5", "flybig": "S9", "indiaone air": "I7", "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# def normalize_airport(value: str) -> str:
#     if not value:
#         return value
#     v = value.strip().lower()
#     return AIRPORT_CODE_MAP.get(v, v.upper())


# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return int(cleaned) if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(x in raw for x in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) == 2 and a.isalnum():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# # -----------------------------
# # SerpAPI Calls
# # -----------------------------
# def extract_flights(results):
#     flights = []
#     for key in ("best_flights", "other_flights", "flights_results"):
#         flights += results.get(key, []) or []
#     return flights


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     amount = None
#     if isinstance(flight.get("price"), dict):
#         amount = flight["price"].get("amount")
#     elif "price_amount" in flight:
#         amount = flight["price_amount"]
#     try:
#         return int(str(amount).replace(",", "")) <= int(max_price)
#     except Exception:
#         return True


# def get_flights(departure_id, arrival_id, departure_date, max_price=None, include_airlines=None):
#     dep = normalize_airport(departure_id)
#     arr = normalize_airport(arrival_id)
#     if len(dep) != 3 or len(arr) != 3:
#         print(f"[ERROR] Invalid IATA codes -> departure={dep}, arrival={arr}")
#         return []

#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": "google_flights",
#         "hl": os.getenv("LANGUAGE") or "en",
#         "gl": os.getenv("COUNTRY") or "in",
#         "type": int(os.getenv("FLIGHT_TYPE", "2")),
#         "currency": os.getenv("CURRENCY") or "INR",
#         "departure_id": dep,
#         "arrival_id": arr,
#         "outbound_date": departure_date,
#         "show_hidden": "true",
#         "deep_search": "true",
#         "no_cache": True,
#     }

#     if max_price:
#         cleaned_price = normalize_price(max_price)
#         if cleaned_price:
#             params["max_price"] = cleaned_price

#     mapped_airlines = map_airlines(include_airlines)
#     if mapped_airlines:
#         params["include_airlines"] = mapped_airlines

#     print("[DEBUG] SerpAPI params =>", params)
#     search = GoogleSearch(params)
#     results = search.get_dict()

#     if results and "error" in results:
#         print("[DEBUG] Booking error:", results["error"])
#         return []

#     flights = extract_flights(results)
#     print(f"[DEBUG] Raw flights retrieved: {len(flights)}")
#     return flights

# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": "google_flights",
#             "hl": os.getenv("LANGUAGE") or "en",
#             "gl": os.getenv("COUNTRY") or "in",
#             "currency": os.getenv("CURRENCY") or "INR",
#             "type": int(os.getenv("FLIGHT_TYPE", "2")),
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#             "no_cache": True,
#         }
#         print("🔎 [DEBUG] Fetching booking options with:", params)
#         search = GoogleSearch(params)
#         return search.get_dict()
#     except Exception as e:
#         print(f"❌ Error fetching booking options for token {booking_token}: {e}")
#         return None

# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     include_airlines: str = None,
#     max_price: str = None
# ):
#     """
#     Two-step fetch: summary flights, then hydrate each with booking_token.
#     Returns [{ "flight_data": [...segments...], "booking_options": [...] }, ...]
#     """
#     print(f"[DEBUG] args: dep={departure_id}, arr={arrival_id}, date={departure_date}, inc_airlines={include_airlines}, max_price={max_price}")

#     # 1) summary
#     flights = get_flights(departure_id, arrival_id, departure_date, max_price, include_airlines)
#     if not flights:
#         return []

#     # budget prefilter
#     flights = [f for f in flights if is_flight_under_budget(f, max_price)]
#     print(f"[DEBUG] under budget: {len(flights)}")

#     hydrated = []
#     for f in flights:
#         token = f.get("booking_token")
#         booking_opts = []
#         segments = []

#         # 2) booking hydrate
#         if token:
#             bd = fetch_booking_options(token, departure_date, departure_id, arrival_id)
#             if bd:
#                 # booking options
#                 if isinstance(bd.get("booking_options"), list):
#                     booking_opts = bd["booking_options"]

#                 # selected flights → segments
#                 sel = bd.get("selected_flights")
#                 if isinstance(sel, list) and sel:
#                     head = sel[0]
#                     if isinstance(head, dict):
#                         if isinstance(head.get("flights"), list) and head["flights"]:
#                             segments = head["flights"]

#         # fallback to summary segments if booking had none
#         if not segments and isinstance(f.get("flights"), list) and f["flights"]:
#             segments = f["flights"]

#         # final fallback: synthesize from top-level if even segments absent
#         if not segments:
#             price_obj = f.get("price", {})
#             price = price_obj.get("amount") if isinstance(price_obj, dict) else f.get("price_amount")
#             segments = [{
#                 "airline": f.get("airline", ""),
#                 "airline_logo": f.get("airline_logo", ""),
#                 "flight_number": f.get("flight_number", ""),
#                 "departure_airport": f.get("departure_airport", {}),
#                 "arrival_airport": f.get("arrival_airport", {}),
#                 "duration": f.get("duration", ""),
#                 "price": price,
#                 "travel_class": f.get("travel_class", ""),
#                 "legroom": f.get("legroom", "")
#             }]

#         # normalize segments to your card fields
#         flight_cards = []
#         for s in segments:
#             price_obj = s.get("price", {})
#             price = price_obj.get("amount") if isinstance(price_obj, dict) else s.get("price") or s.get("price_amount")

#             dep_air = s.get("departure_airport", {})
#             arr_air = s.get("arrival_airport", {})

#             flight_cards.append({
#                 "airline": s.get("airline", "") or f.get("airline", ""),
#                 "airline_logo": s.get("airline_logo", "") or f.get("airline_logo", ""),
#                 "flight_number": s.get("flight_number", "") or f.get("flight_number", ""),
#                 "departure_airport": dep_air.get("name", "") if isinstance(dep_air, dict) else "",
#                 "departure_time": dep_air.get("time", "") if isinstance(dep_air, dict) else "",
#                 "arrival_airport": arr_air.get("name", "") if isinstance(arr_air, dict) else "",
#                 "arrival_time": arr_air.get("time", "") if isinstance(arr_air, dict) else "",
#                 "duration": s.get("duration", "") or f.get("duration", ""),
#                 "price": price,
#                 "travel_class": s.get("travel_class", "") or f.get("travel_class", ""),
#                 "legroom": s.get("legroom", "") or f.get("legroom", "")
#             })

#         hydrated.append({
#             "flight_data": flight_cards,
#             "booking_options": booking_opts
#         })

#     print(f"[INFO] hydrated: {len(hydrated)}")
#     return hydrated


#shows cards as well but without info and works with both filter (OBOB)
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# AIRPORT_CODE_MAP = {
#     "delhi": "DEL", "new delhi": "DEL", "del": "DEL",
#     "mumbai": "BOM", "bombay": "BOM", "bom": "BOM",
#     "chennai": "MAA", "madras": "MAA",
#     "bangalore": "BLR", "bengaluru": "BLR", "blr": "BLR",
#     "kolkata": "CCU", "calcutta": "CCU",
#     "hyderabad": "HYD", "ahmedabad": "AMD", "pune": "PNQ",
#     "goa": "GOI", "lucknow": "LKO", "srinagar": "SXR", "jaipur": "JAI",
#     "kochi": "COK", "cochin": "COK", "thiruvananthapuram": "TRV",
#     "patna": "PAT", "bhubaneswar": "BBI", "indore": "IDR",
#     "vadodara": "BDQ", "visakhapatnam": "VTZ", "varanasi": "VNS", "guwahati": "GAU",
# }

# AIRLINE_MAP = {
#     "air india": "AI", "indigo": "6E", "spicejet": "SG",
#     "goair": "G8", "vistara": "UK", "air asia": "I5",
#     "akasa": "QP", "air india express": "IX", "alliance air": "9I",
#     "star air": "S5", "flybig": "S9", "indiaone air": "I7", "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# def normalize_airport(value: str) -> str:
#     if not value:
#         return value
#     v = value.strip().lower()
#     return AIRPORT_CODE_MAP.get(v, v.upper())


# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(x in raw for x in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# def extract_flights(results):
#     """
#     Normalize all possible SerpAPI flight data containers.
#     """
#     flights = []
#     if "best_flights" in results:
#         flights += results.get("best_flights", [])
#     if "other_flights" in results:
#         flights += results.get("other_flights", [])
#     if "flights_results" in results:
#         flights += results.get("flights_results", [])
#     return flights


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max = normalize_price(max_price)
#     if not cleaned_max:
#         return True

#     amount = None
#     if isinstance(flight.get("price"), dict):
#         amount = flight["price"].get("amount")
#     elif "price_amount" in flight:
#         amount = flight["price_amount"]

#     try:
#         return int(str(amount).replace(",", "")) <= int(cleaned_max)
#     except Exception:
#         return True


# def get_flights(departure_id, arrival_id, departure_date, max_price=None, include_airlines=None):
#     dep = normalize_airport(departure_id)
#     arr = normalize_airport(arrival_id)
#     if len(dep) != 3 or len(arr) != 3:
#         print(f"[ERROR] Invalid IATA codes -> departure={dep}, arrival={arr}")
#         return []

#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": dep,
#         "arrival_id": arr,
#         "outbound_date": departure_date,
#         "show_hidden": "true",
#         "deep_search": "true",
#         "no_cache": True,
#     }

#     cleaned_price = normalize_price(max_price)
#     if cleaned_price:
#         params["max_price"] = cleaned_price

#     mapped_airlines = map_airlines(include_airlines)
#     if mapped_airlines:
#         params["include_airlines"] = mapped_airlines

#     print("[DEBUG] SerpAPI params =>", params)

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     if not results:
#         print("[DEBUG] Empty SerpAPI response.")
#         return []

#     if "error" in results:
#         print("[DEBUG] SerpAPI error:", results["error"])
#         return []

#     flights = extract_flights(results)
#     print(f"[DEBUG] Raw flights retrieved: {len(flights)}")
#     return flights

# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     """
#     Fetch booking options for a given booking_token.
#     """
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "hl": os.getenv("LANGUAGE"),
#             "gl": os.getenv("COUNTRY"),
#             "currency": os.getenv("CURRENCY"),
#             "type": os.getenv("FLIGHT_TYPE"),
#             "no_cache": True,
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         print("🔎 [DEBUG] Fetching booking options with:", params)

#         search = GoogleSearch(params)
#         results = search.get_dict()
#         return results
#     except Exception as e:
#         print(f"❌ Error fetching booking options for token {booking_token}: {e}")
#         return None
# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     include_airlines: str = None,
#     max_price: str = None
# ):
#     """
#     Fetch flights from SerpAPI and return normalized JSON for frontend card rendering.

#     Args:
#         departure_id: Origin airport/city identifier (e.g., "DEL").
#         arrival_id: Destination airport/city identifier (e.g., "BOM").
#         departure_date: Outbound date in YYYY-MM-DD.
#         include_airlines: Comma-separated airline names or IATA codes to include.
#         max_price: Maximum price threshold in INR (e.g., "7000" or "₹7,000").

#     Returns:
#         List of normalized flight dicts formatted for frontend display.
#     """
#     print(f"[DEBUG] Incoming tool args: departure_id={departure_id}, arrival_id={arrival_id}, departure_date={departure_date}, include_airlines={include_airlines}, max_price={max_price}")
#     print("🚀 [INFO] Running get_flight_with_aggregator")
#     print(f"   From {departure_id} → {arrival_id} on {departure_date}")
#     print(f"   Airlines: {include_airlines or 'any'} | Max Price: {max_price or 'no limit'}")

#     # Call SerpAPI
#     flights = get_flights(departure_id, arrival_id, departure_date, max_price, include_airlines)

#     # Apply budget filter
#     under_budget = [f for f in flights if is_flight_under_budget(f, max_price)]
#     print(f"🔎 [DEBUG] Flights under budget: {len(under_budget)}")

#     # ---- Normalize response for frontend ----
#     normalized = []
#     for f in under_budget:
#         price_obj = f.get("price", {})
#         if isinstance(price_obj, dict):
#             price = price_obj.get("amount")
#         else:
#             price = f.get("price_amount")

#         # Extract booking options cleanly
#         booking_sites = []
#         for b in f.get("booking_options", []):
#             price_data = b.get("price", {})
#             amount = None
#             if isinstance(price_data, dict):
#                 amount = price_data.get("amount")
#             elif isinstance(price_data, (int, float, str)):
#                 amount = price_data
#             booking_sites.append({
#                 "agency": b.get("agency", "").strip(),
#                 "price": amount,
#                 "link": b.get("link", "")
#             })

#         # Wrap flight details inside "flight_data" array
#         normalized.append({
#             "flight_data": [{
#                 "airline": f.get("airline", ""),
#                 "airline_logo": f.get("airline_logo", ""),
#                 "flight_number": f.get("flight_number", ""),
#                 "departure_airport": f.get("departure_airport", {}).get("name", ""),
#                 "departure_time": f.get("departure_airport", {}).get("time", ""),
#                 "arrival_airport": f.get("arrival_airport", {}).get("name", ""),
#                 "arrival_time": f.get("arrival_airport", {}).get("time", ""),
#                 "duration": f.get("duration", ""),
#                 "price": price,
#                 "travel_class": f.get("travel_class", ""),
#                 "legroom": f.get("legroom", "")
#             }],
#             "booking_options": booking_sites
#         })

#     print(f"✅ [INFO] Normalized {len(normalized)} flights for frontend")
#     return normalized

# #THIS ONE WORKS FOR PREFERRED AIRLINES AND MAX PRICE (OAOA)
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# AIRPORT_CODE_MAP = {
#     "delhi": "DEL", "new delhi": "DEL", "del": "DEL",
#     "mumbai": "BOM", "bombay": "BOM", "bom": "BOM",
#     "chennai": "MAA", "madras": "MAA",
#     "bangalore": "BLR", "bengaluru": "BLR", "blr": "BLR",
#     "kolkata": "CCU", "calcutta": "CCU",
#     "hyderabad": "HYD", "ahmedabad": "AMD", "pune": "PNQ",
#     "goa": "GOI", "lucknow": "LKO", "srinagar": "SXR", "jaipur": "JAI",
#     "kochi": "COK", "cochin": "COK", "thiruvananthapuram": "TRV",
#     "patna": "PAT", "bhubaneswar": "BBI", "indore": "IDR",
#     "vadodara": "BDQ", "visakhapatnam": "VTZ", "varanasi": "VNS", "guwahati": "GAU",
# }

# AIRLINE_MAP = {
#     "air india": "AI", "indigo": "6E", "spicejet": "SG",
#     "goair": "G8", "vistara": "UK", "air asia": "I5",
#     "akasa": "QP", "air india express": "IX", "alliance air": "9I",
#     "star air": "S5", "flybig": "S9", "indiaone air": "I7", "fly91": "IC",
# }

# ANY_TOKENS = {"any", "any airline", "no preference", "no airline", "all airlines"}


# def normalize_airport(value: str) -> str:
#     if not value:
#         return value
#     v = value.strip().lower()
#     return AIRPORT_CODE_MAP.get(v, v.upper())


# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     if not user_input:
#         return None
#     raw = str(user_input).lower().strip()
#     if any(x in raw for x in ANY_TOKENS):
#         return None
#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []
#     for a in airlines:
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break
#     return ",".join(set(codes)) if codes else None


# def extract_flights(results):
#     """
#     Normalize all possible SerpAPI flight data containers.
#     """
#     flights = []
#     if "best_flights" in results:
#         flights += results.get("best_flights", [])
#     if "other_flights" in results:
#         flights += results.get("other_flights", [])
#     if "flights_results" in results:
#         flights += results.get("flights_results", [])
#     return flights


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max = normalize_price(max_price)
#     if not cleaned_max:
#         return True

#     amount = None
#     if isinstance(flight.get("price"), dict):
#         amount = flight["price"].get("amount")
#     elif "price_amount" in flight:
#         amount = flight["price_amount"]

#     try:
#         return int(str(amount).replace(",", "")) <= int(cleaned_max)
#     except Exception:
#         return True


# def get_flights(departure_id, arrival_id, departure_date, max_price=None, include_airlines=None):
#     dep = normalize_airport(departure_id)
#     arr = normalize_airport(arrival_id)
#     if len(dep) != 3 or len(arr) != 3:
#         print(f"[ERROR] Invalid IATA codes -> departure={dep}, arrival={arr}")
#         return []

#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": dep,
#         "arrival_id": arr,
#         "outbound_date": departure_date,
#         "show_hidden": "true",
#         "deep_search": "true",
#         "no_cache": True,
#     }

#     cleaned_price = normalize_price(max_price)
#     if cleaned_price:
#         params["max_price"] = cleaned_price

#     mapped_airlines = map_airlines(include_airlines)
#     if mapped_airlines:
#         params["include_airlines"] = mapped_airlines

#     print("[DEBUG] SerpAPI params =>", params)

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     if not results:
#         print("[DEBUG] Empty SerpAPI response.")
#         return []

#     if "error" in results:
#         print("[DEBUG] SerpAPI error:", results["error"])
#         return []

#     flights = extract_flights(results)
#     print(f"[DEBUG] Raw flights retrieved: {len(flights)}")
#     return flights

# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     """
#     Fetch booking options for a given booking_token.
#     """
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "hl": os.getenv("LANGUAGE"),
#             "gl": os.getenv("COUNTRY"),
#             "currency": os.getenv("CURRENCY"),
#             "type": os.getenv("FLIGHT_TYPE"),
#             "no_cache": True,
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         print("🔎 [DEBUG] Fetching booking options with:", params)

#         search = GoogleSearch(params)
#         results = search.get_dict()
#         return results
#     except Exception as e:
#         print(f"❌ Error fetching booking options for token {booking_token}: {e}")
#         return None


# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     include_airlines: str = None,
#     max_price: str = None
# ):
#     """
#     Fetch flights from SerpAPI and return only those that match the optional
#     airline filter and are under the given max price.

#     Args:
#         departure_id: Origin airport/city identifier (e.g., "BOM").
#         arrival_id: Destination airport/city identifier (e.g., "DEL").
#         departure_date: Outbound date in YYYY-MM-DD.
#         include_airlines: Comma-separated airline names or IATA codes to include.
#         max_price: Maximum price threshold; accepts strings like "₹ 20,000".

#     Returns:
#         A list of flight dicts filtered by airlines and price.
#     """
#     print(f"[DEBUG] Incoming tool args: departure_id={departure_id}, arrival_id={arrival_id}, departure_date={departure_date}, include_airlines={include_airlines}, max_price={max_price}")
#     print("🚀 [INFO] Running get_flight_with_aggregator")
#     print(f"   From {departure_id} → {arrival_id} on {departure_date}")
#     print(f"   Airlines: {include_airlines or 'any'} | Max Price: {max_price or 'no limit'}")

#     flights = get_flights(departure_id, arrival_id, departure_date, max_price, include_airlines)
#     under_budget = [f for f in flights if is_flight_under_budget(f, max_price)]
#     return under_budget

# # this code runs max price and preferred flights
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# # Airline normalization map
# AIRLINE_MAP = {
#     "air india": "AI",
#     "indigo": "6E",
#     "spicejet": "SG",
#     "goair": "G8",
#     "vistara": "UK",
#     "air asia": "I5",
#     "star air": "S5",
#     "akasa": "QP",
#     "air india express": "IX",
#     "alliance air": "9I",
#     "air india regional": "CD",
#     "qatar airways": "QR",
#     "emirates": "EK",
#     "etihad": "EY",
#     "british airways": "BA",
#     "lufthansa": "LH",
#     "singapore airlines": "SQ"
# }


# def normalize_price(value):
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def map_airlines(user_input):
#     """
#     Normalize and map airline names or codes to IATA codes.
#     Handles multiple comma-separated airlines.
#     """
#     if not user_input:
#         return None

#     raw = str(user_input).lower().strip()
#     if any(x in raw for x in ["any", "no preference", "no specific", "all airlines"]):
#         return None

#     airlines = [a.strip().lower() for a in raw.split(",") if a.strip()]
#     codes = []

#     for a in airlines:
#         # Direct IATA code
#         if len(a) <= 3 and a.isalpha():
#             codes.append(a.upper())
#         # Map full name to code
#         elif a in AIRLINE_MAP:
#             codes.append(AIRLINE_MAP[a])
#         else:
#             # Try fuzzy match (contains key)
#             for k, v in AIRLINE_MAP.items():
#                 if k.replace(" ", "") in a.replace(" ", ""):
#                     codes.append(v)
#                     break

#     return ",".join(set(codes)) if codes else None


# def is_flight_under_budget(flight, max_price):
#     if not max_price:
#         return True
#     cleaned_max_price = normalize_price(max_price)
#     if not cleaned_max_price:
#         return True

#     price_amount = None
#     price_obj = flight.get("price", {})
#     if isinstance(price_obj, dict):
#         price_amount = price_obj.get("amount")

#     if price_amount is None:
#         price_amount = flight.get("price_amount")

#     if price_amount:
#         try:
#             price_int = int(str(price_amount).replace(",", ""))
#             return price_int <= int(cleaned_max_price)
#         except (ValueError, TypeError):
#             return True
#     return True


# def get_flights(departure_id, arrival_id, departure_date, max_price=None, include_airlines=None):
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "no_cache": True,
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#         "show_hidden": "true",
#         "deep_search": "true",
#     }

#     if max_price:
#         cleaned = normalize_price(max_price)
#         if cleaned:
#             params["max_price"] = cleaned

#     mapped_airlines = map_airlines(include_airlines)
#     if mapped_airlines:
#         params["include_airlines"] = mapped_airlines
#         print(f"✈️ [INFO] Filtering flights by airlines: {mapped_airlines}")
#     else:
#         print("🌍 [INFO] No airline filter applied (user said any airline)")

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     all_flights = results.get("best_flights", []) + results.get("other_flights", [])
#     print(f"🔎 [DEBUG] SerpAPI returned {len(all_flights)} flights")
#     return all_flights


# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     include_airlines: str = None,
#     max_price: str = None
# ):
#     """
#     Fetch flights from SerpAPI and return only those that match the optional
#     airline filter and are under the given max price.

#     Args:
#         departure_id: Origin airport/city identifier (e.g., "BOM").
#         arrival_id: Destination airport/city identifier (e.g., "DEL").
#         departure_date: Outbound date in YYYY-MM-DD.
#         include_airlines: Comma-separated airline names or IATA codes to include.
#         max_price: Maximum price threshold; accepts strings like "₹ 20,000".

#     Returns:
#         A list of flight dicts filtered by airlines and price.
#     """
#     print("🚀 [INFO] Running get_flight_with_aggregator")
#     print(f"   From {departure_id} → {arrival_id} on {departure_date}")
#     print(f"   Airlines: {include_airlines or 'any'} | Max Price: {max_price or 'no limit'}")

#     flights = get_flights(departure_id, arrival_id, departure_date, max_price, include_airlines)
#     under_budget = [f for f in flights if is_flight_under_budget(f, max_price)]
#     return under_budget




#this get_flights returns flight details from serpapi but validates locally  and on server side reduced results from 54 to 49 for 5000rs max price
# import os
# import re
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()

# def normalize_price(value):
#     """
#     Normalize a price string into digits only.
#     Examples:
#       "Rs19000" -> "19000"
#       "₹ 19,000" -> "19000"
#       "19000" -> "19000"
#     Returns None if no valid digits found.
#     """
#     if not value:
#         return None
#     cleaned = re.sub(r"[^\d]", "", str(value))
#     return cleaned if cleaned.isdigit() else None


# def is_flight_under_budget(flight, max_price):
#     """
#     Quick check if a flight is under budget before making expensive booking API calls.
#     Returns True if flight is under budget or if price cannot be determined.
#     """
#     if not max_price:
#         return True  # No budget limit
    
#     cleaned_max_price = normalize_price(max_price)
#     if not cleaned_max_price:
#         return True  # Invalid max_price, show all flights
    
#     # Extract price from flight data
#     price_amount = None
#     price_obj = flight.get("price", {})
#     if isinstance(price_obj, dict):
#         price_amount = price_obj.get("amount")
    
#     if price_amount is None:
#         price_amount = flight.get("price_amount")
    
#     if price_amount:
#         try:
#             price_int = int(str(price_amount).replace(",", ""))
#             is_under = price_int <= int(cleaned_max_price)
#             print(f"💰 [DEBUG] Flight price {price_int} {'≤' if is_under else '>'} max {cleaned_max_price}")
#             return is_under
#         except (ValueError, TypeError):
#             print(f"⚠️ [DEBUG] Could not parse price: {price_amount}, including flight")
#             return True  # Include flights with unparseable prices
    
#     print(f"⚠️ [DEBUG] No price found for flight, including anyway")
#     return True  # Include flights without price info


# def get_flights(departure_id, arrival_id, departure_date, max_price=None):
#     """
#     Call SerpAPI Google Flights engine to fetch flights.
#     Uses SerpAPI's max_price filter to reduce API calls.
#     """
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "no_cache": True,
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#     }

#     # Use SerpAPI's max_price filter to reduce API calls
#     if max_price:
#         cleaned = normalize_price(max_price)
#         if cleaned:
#             params["max_price"] = cleaned
#             print(f"🔎 [DEBUG] Using SerpAPI max_price filter: {cleaned}")

#     print("🔎 [DEBUG] Params sent to SerpAPI:", params)

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     best_flights = results.get("best_flights", [])
#     other_flights = results.get("other_flights", [])
#     all_flights = best_flights + other_flights
    
#     print(f"🔎 [DEBUG] SerpAPI returned {len(all_flights)} flights")
#     return all_flights


# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     """
#     Fetch booking options for a given booking_token.
#     """
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "hl": os.getenv("LANGUAGE"),
#             "gl": os.getenv("COUNTRY"),
#             "currency": os.getenv("CURRENCY"),
#             "type": os.getenv("FLIGHT_TYPE"),
#             "no_cache": True,
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         print("🔎 [DEBUG] Fetching booking options with:", params)

#         search = GoogleSearch(params)
#         results = search.get_dict()
#         return results
#     except Exception as e:
#         print(f"❌ Error fetching booking options for token {booking_token}: {e}")
#         return None


# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     max_price: str = None
# ):
#     """
#     Get flight information with aggregated booking options.
#     Uses SerpAPI max_price filter + client-side budget check to minimize API calls.
#     Returns a Python list of dicts (not a JSON string).
    
#     Args:
#         max_price: Can be a number string (e.g., "15000"), None, or "no preference"
#     """
#     print("🚀 [INFO] Running get_flight_with_aggregator")
#     print("   Departure:", departure_id)
#     print("   Arrival:", arrival_id)
#     print("   Date:", departure_date)
#     print("   Max Price:", max_price)

#     # Handle "no preference" cases
#     processed_max_price = None
#     if max_price:
#         max_price_lower = str(max_price).lower().strip()
#         if any(phrase in max_price_lower for phrase in ["no preference", "no budget", "any price", "unlimited", "no limit"]):
#             processed_max_price = None
#             print("🔓 [INFO] No price limit - showing all flights")
#         else:
#             processed_max_price = max_price
#             print(f"💰 [INFO] Price limit set to: {processed_max_price}")

#     # Stage 1: Get flights with SerpAPI max_price filter (reduces initial results)
#     all_flights = get_flights(departure_id, arrival_id, departure_date, max_price=processed_max_price)
    
#     # Stage 2: Filter flights before making expensive booking API calls
#     budget_filtered_flights = []
#     for flight in all_flights:
#         if is_flight_under_budget(flight, processed_max_price):
#             budget_filtered_flights.append(flight)
    
#     print(f"🔎 [DEBUG] Filtered {len(all_flights)} flights to {len(budget_filtered_flights)} under budget")
    
#     # Stage 3: Only make booking API calls for flights under budget
#     enhanced_flights = []
#     api_calls_made = 0
    
#     for flight in budget_filtered_flights:
#         token = flight.get("booking_token")
#         if token:
#             api_calls_made += 1
#             print(f"📞 [DEBUG] Making booking API call #{api_calls_made} for token: {token[:10]}...")
            
#             booking_options = fetch_booking_options(token, departure_date, departure_id, arrival_id)
#             if not booking_options:
#                 continue

#             selected = booking_options.get("selected_flights", [])
#             booking_opts = booking_options.get("booking_options", [])

#             flight_obj = []
#             if selected and isinstance(selected, list):
#                 first = selected[0]
#                 if isinstance(first, dict) and first.get("flights"):
#                     flight_obj = first.get("flights")

#             enhanced_flights.append({
#                 "flight_data": flight_obj,
#                 "booking_options": booking_opts,
#             })

#     print(f"✅ [INFO] Made {api_calls_made} booking API calls (reduced from {len(all_flights)} potential calls)")
#     return enhanced_flights




#this getflights returns flight details from serpapi but is empty array
# import os
# import json
# import re
# import datetime
# from dotenv import load_dotenv
# from serpapi import GoogleSearch
# from langchain_core.tools import tool

# load_dotenv()


# def get_flights(departure_id, arrival_id, departure_date, max_price: int = None, outbound_times: str = None, include_airlines: str = None):
#     """
#     Fetches flights from SerpAPI with optional parameters like outbound_times, max_price, and include_airlines.
#     If no include_airlines are specified or found, shows all flights.
#     """
#     params = {
#         "api_key": os.getenv("SERPAPI_API_KEY"),
#         "engine": os.getenv("SEARCH_ENGINE"),
#         "hl": os.getenv("LANGUAGE"),
#         "gl": os.getenv("COUNTRY"),
#         "currency": os.getenv("CURRENCY"),
#         "no_cache": True,
#         "type": os.getenv("FLIGHT_TYPE"),
#         "departure_id": departure_id,
#         "arrival_id": arrival_id,
#         "outbound_date": departure_date,
#         "include_airlines": "air india",
#         "max_price": "15208",
#         "outbound_times": "6",
#     }

#     if outbound_times:
#         params["outbound_times"] = outbound_times

#     if include_airlines:
#         # Map common airline names and alliances to SerpAPI codes
#         airline_map = {
#             "air india": "AI",
#             "indigo": "6E",
#             "spicejet": "SG",
#             "goair": "G8",
#             "vistara": "UK",
#             "air asia": "I5",
#         }
#         codes = []
#         for airline in include_airlines.split(","):
#             airline = airline.strip().lower()
#             if airline in airline_map:
#                 codes.append(airline_map[airline])
#         if codes:
#             params["airlines"] = ",".join(codes)

#     search = GoogleSearch(params)
#     results = search.get_dict()

#     best_flights = results.get("best_flights", [])
#     other_flights = results.get("other_flights", [])
#     all_flights = best_flights + other_flights

#     # Safety filter for max_price
#     if max_price:
#         filtered_flights = []
#         for flight in all_flights:
#             if not isinstance(flight, dict):
#                 continue
#             price = flight.get("price", {}).get("amount", 0)
#             if price <= max_price:
#                 filtered_flights.append(flight)
#         return filtered_flights

#     return all_flights


# def fetch_booking_options(booking_token, departure_date, departure_id, arrival_id):
#     """
#     Fetches detailed booking options for a flight given its booking token.
#     """
#     try:
#         params = {
#             "api_key": os.getenv("SERPAPI_API_KEY"),
#             "engine": os.getenv("SEARCH_ENGINE"),
#             "hl": os.getenv("LANGUAGE"),
#             "gl": os.getenv("COUNTRY"),
#             "currency": os.getenv("CURRENCY"),
#             "type": os.getenv("FLIGHT_TYPE"),
#             "no_cache": True,
#             "departure_id": departure_id,
#             "arrival_id": arrival_id,
#             "outbound_date": departure_date,
#             "booking_token": booking_token,
#             "show_hidden": "true",
#             "deep_search": "true",
#         }

#         search = GoogleSearch(params)
#         results = search.get_dict()
#         return results
#     except Exception as e:
#         print(f"Error fetching booking options for token {booking_token}: {e}")
#         return None


# @tool
# def get_flight_with_aggregator(
#     departure_id: str,
#     arrival_id: str,
#     departure_date: str,
#     max_price: int = None,
#     departure_time: str = None,
#     include_airlines: str = None
# ) -> str:
#     """
#     Get flight information with aggregated booking options from multiple airlines.
#     Supports filtering by max price, preferred departure time, and included airlines.
#     Returns a JSON string with flight data.
#     """
#     # Default to current year if year not specified
#     today = datetime.date.today()
#     if len(departure_date.split("-")) == 2:  # e.g., "10-21"
#         departure_date = f"{today.year}-{departure_date}"

#     # Map named periods to SerpAPI outbound_times
#     outbound_map = {
#         "morning": "4,11",
#         "afternoon": "12,17",
#         "evening": "18,21",
#         "night": "22,3",
#     }

#     outbound_times = None
#     if departure_time:
#         lower = departure_time.lower().strip()
#         if lower in outbound_map:
#             outbound_times = outbound_map[lower]
#         else:
#             match = re.search(r"(\d{1,2})(?::\d{2})?\s*(am|pm)?", lower)
#             if match:
#                 hour = int(match.group(1))
#                 meridiem = match.group(2)
#                 if meridiem == "pm" and hour != 12:
#                     hour += 12
#                 if meridiem == "am" and hour == 12:
#                     hour = 0
#                 start = max(hour - 1, 0)
#                 end = min(hour + 1, 23)
#                 outbound_times = f"{start},{end}"

#     # Fetch flights
#     all_flights = get_flights(
#         departure_id,
#         arrival_id,
#         departure_date,
#         max_price=max_price,
#         outbound_times=outbound_times,
#         include_airlines=include_airlines
#     )

#     # Filter by price
#     filtered_flights = []
#     for flight in all_flights:
#         price = flight.get("price", {}).get("amount", 0) if isinstance(flight, dict) else 0
#         if max_price and price > max_price:
#             continue
#         filtered_flights.append(flight)

#     # Aggregate booking options
#     enhanced_flights = []
#     for flight in filtered_flights:
#         booking_token = flight.get("booking_token")
#         if not booking_token:
#             continue
#         booking_options = fetch_booking_options(booking_token, departure_date, departure_id, arrival_id)
#         if not booking_options:
#             continue
#         selected = booking_options.get("selected_flights", [])
#         booking_opts = booking_options.get("booking_options", [])
#         flight_obj = selected[0].get("flights") if selected and isinstance(selected, list) and selected[0].get("flights") else []
#         enhanced_flights.append({
#             "flight_data": flight_obj,
#             "booking_options": booking_opts,
#         })

#     return json.dumps(enhanced_flights[:10], indent=2)