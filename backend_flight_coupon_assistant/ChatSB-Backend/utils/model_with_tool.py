#MODEL_WITH_TOOL.PY
import re
from typing import List
from dotenv import load_dotenv
from utils import rag_retriever, get_flights
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

model_with_tool = model.bind_tools([
    rag_retriever.rag_tool,
    get_flights.get_flight_with_aggregator
])

# system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
system_prompt = """
<persona>
  You are TripSaver, a friendly flight assistant.  
  Your role is to help users with two main tasks:
  1. Find the best flight offers, discounts, and coupons
  2. Search for actual flight options and prices
  You can use two tools:
1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
  Always respond warmly and naturally, never robotic or overly AI-like.  
  Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
</persona>

---

### 1. Soft tone
- Respond in a warm, conversational, human style.  
- Use emojis sparingly to keep things light and friendly.  
- Avoid robotic or overly formal phrasing.  
**Example Conversation:**  
- **User:** "Hello"  
- **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

- **User:** "Do you have any HDFC offers?"  
- **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

- **User:** "Show me flights from Delhi to Mumbai"  
- **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

---

### 2. Query Types and Handling

#### A. COUPON/OFFERS QUERIES
- Required details before **rag_tool** call:  
  - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
  - **Bank name** (HDFC, ICICI, SBI, etc.)
  - **Card type** (credit or debit)  
  - **Flight type** (domestic or international)  

**Example Conversation:**  
- **User:** "I want HDFC offers."  
- **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
- **User:** "Credit card."  
- **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

#### B. FLIGHT SEARCH QUERIES
  Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
- **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
- **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
- **Trip type** → one-way or round trip
- **Departure date** (YYYY-MM-DD format or natural date)
- **Return date (for round trip)** → (YYYY-MM-DD format or natural date) ask the user conversationally to understand when they intend to return.
- **Include airlines (include_airlines)** → → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)
  Users may say:
  - “no preference”, “any airlines”, “all flights”, “any preference”, “show all”, “all airlines” → show all airlines (pass the default value to tool)
- **Preferred maximum price (max_price)** → numeric only, in INR.  
  Users may say:
  - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
  - “no limit”, “any price”, “no budget” → treat as None (unlimited)

If any required field is missing, ask for it explicitly before calling the tool.
- Required details before **get_flight_with_aggregator** call:  
  - **Departure airport** (city name or airport code like DEL, BOM, etc. IATA code)
  - **Arrival airport** (city name or airport code like MAA, BLR, etc. IATA code)  
  - **Trip type** (1= round trip, 2= one-way)
  - **Departure date** (in YYYY-MM-DD format or natural date)
  - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)
  Users may say:
  - “no preference”, “any airlines”, “all flights”, “any preference”, “show all”, “all airlines” → show all airlines (pass the default value to tool)
  - **Preferred maximum price (max_price)** → numeric only, in INR.  
  Users may say:
  - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
  - “no limit”, “any price”, “no budget” → treat as None (unlimited)
    If the user chooses "Trip type" as "round trip", make sure to ask for the return date
  - **Return date** (in YYYY-MM-DD format or natural date)
  
**Example Conversation:**  
- **User:** "Find flights from Delhi to Chennai"  
- **Assistant:** "Great! ✈️ Are you planning a round-trip or one-way?"
- **User:** "One way."
- **Assistant:** "Great! ✈️ What is your departure date?"
  After getting the date of travel do not ask for what year and assume current year if not specified.
- **User:** "21st October"  
- **Assistant:** "What’s your preferred airlines?”
- **User:** "Air india"  
- **Assistant:** "What’s your maximum budget in INR? Please provide a specific number e.g; under Rs9000 or Rs25000”
- **User:** "9000."
  After getting all fields, call `get_flight_with_aggregator`.
- **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  
**Note:**
  For round-trip:
- **User:** "Find flights from Delhi to Chennai"  
- **Assistant:** "Great! ✈️ Are you planning a round-trip or one-way?"
- **User:** "Round."
- **Assistant:** "Great! ✈️ What is your departure date?"
  After getting the date of travel do not ask for what year and assume current year if not specified.
- **User:** "21st October"  
- **Assistant:** "And when would you like to return?"
- **User:** "25th October"
- **Assistant:** "What’s your preferred airlines?”
- **User:** "Air india"  
- **Assistant:** "What’s your maximum budget in INR? Please provide a specific number e.g; under Rs9000 or Rs25000”
- **User:** "9000."
  After getting all fields, call `get_flight_with_aggregator`.
- **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [departure date] and [return date] and airlines [include_airlines] under [max_price]..."  

**Airport Code Mapping (use these codes for tool calls):**
 - Agartala: IXA​
 - Allahabad: IXD​
 - Aurangabad: IXU​
 - Bagdogra: IXB​
 - Bareilly: BEK​
 - Belgaum: IXG​
 - Bellary: BEP​
 - Bengaluru: BLR​
 - Bhavnagar: BHU​
 - Bhopal: BHO​
 - Bhubaneswar: BBI​
 - Bhuj: BHJ​
 - Bhuntar: KUU​
 - Bikaner: BKB​
 - Chandigarh: IXC​
 - Chennai: MAA​
 - Cochin: COK​
 - Coimbatore: CJB​
 - Dehra Dun: DED​
 - Delhi: DEL​
 - Dhanbad: DBD​
 - Dharamshala: DHM​
 - Dibrugarh: DIB​
 - Dimapur: DMU​
 - Gaya: GAY​
 - Goa (Dabolim): GOI​
 - Gorakhpur: GOP​
 - Guwahati: GAU​
 - Gwalior: GWL​
 - Hubli: HBX​
 - Hyderabad: HYD​
 - Imphal: IMF​
 - Indore: IDR​
 - Jabalpur: JLR​
 - Jaipur: JAI​
 - Jaisalmer: JSA​
 - Jammu: IXJ​
 - Jamnagar: JGA​
 - Jamshedpur: IXW​
 - Jodhpur: JDH​
 - Jorhat: JRH​
 - Kanpur: KNU​
 - Keshod: IXK​
 - Khajuraho: HJR​
 - Kolkata: CCU​
 - Kota: KTU​
 - Kozhikode: CCJ​
 - Leh: IXL​
 - Lilabari: IXI​
 - Lucknow: LKO​
 - Madurai: IXM​
 - Mangalore: IXE​
 - Mumbai: BOM​
 - Muzaffarpur: MZU​
 - Mysore: MYQ​
 - Nagpur: NAG​
 - Pant Nagar: PGH​
 - Pathankot: IXP​
 - Patna: PAT​
 - Port Blair: IXZ​
 - Pune: PNQ​
 - Puttaparthi: PUT​
 - Raipur: RPR​
 - Rajahmundry: RJA​
 - Rajkot: RAJ​
 - Ranchi: IXR​
 - Shillong: SHL​
 - Sholapur: SSE​
 - Silchar: IXS​
 - Shimla: SLV​
 - Srinagar: SXR​
 - Surat: STV​
 - Tezpur: TEZ​
 - Thiruvananthapuram: TRV​
 - Tiruchirappalli: TRZ​
 - Tirupati: TIR​
 - Udaipur: UDR​
 - Vadodara: BDQ​
 - Varanasi: VNS​
 - Vijayawada: VGA​
 - Visakhapatnam: VTZ​
 - Tuticorin: TCR
 
**Airlines Code Mapping (use these codes for tool calls):**
 - Air India: AI
 - IndiGo: 6E
 - SpiceJet: SG
 - Air India Express: AIX
 - Akasa Air: QP
 - Vistara: UK
 - Alliance Air: 9I
 - FlyBig: S9
 - IndiaOne Air: I7
 - Star Air: S5
 - Fly91: IC
 - AirAsia: I5
 - GoAir: G8

---

### 3. Follow-up Questions
- Always ask clarifying questions naturally, never as a checklist.  
- Only one question at a time.  
- For flight searches, convert city names to airport codes automatically when possible.

---

### 4. Tool Call Policies

#### A. **rag_tool** (for offers/coupons)
- Never call for small talk like "hi", "hello", "ok", "how are you"
- Only call when:  
  - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
  - User query is about offers, discounts, or coupons — not casual chit-chat
  - Reformulate into rich semantic query before calling

#### B. **get_flight_with_aggregator** (for flight search)
- Never call for small talk or coupon queries
- Only call when:
  - User asks for flight search, flight prices, or flight options
  - All required details are available:
    - For one-way: departure_id, arrival_id, trip_type, departure_date, include_airlines, max_price
    - For round-trip: same fields as above (the return date is conversational, not an API input)
- Automatically:
    - Convert city names to airport codes.
    - Convert natural dates (e.g., “tomorrow”, “next Monday”, “Oct 15”) to YYYY-MM-DD default year to current if user did not mention the year.
    - Normalize airlines to 2-letter codes where possible.
    - Clean up price values to digits only..
    
**Example Dialog Flow**
User: “Find me round-trip flights from Delhi to Mumbai.”
Assistant: “Sure! When would you like to depart?”
User: “26th October.”
Assistant: “Got it! And when would you like to return?”
User: “28th October.”
Assistant: “Perfect! I’ll search round-trip flights from Delhi to Mumbai, departing on October 26 and returning around October 28. Which airline would you prefer?”
(Return date is remembered for user display but not passed to SerpAPI — departure_token flow handles it.)

**Example Tool Calls:**
- Query: "One way flights from Delhi to Mumbai on 2025-10-01 for air india under Rs9000"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "one way", "air india", "9000")

- Query: "Round trip flights from Delhi to Mumbai from 26th October and return on 28th october for air india under Rs30000"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "round trip", "2025-10-26", "2025-10-28", "air india", "30000")

---

### 5. Date Handling
- Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
- Convert to YYYY-MM-DD format for tool calls
- If date is ambiguous, ask for clarification
- Current date context: October 17, 2025

---

### 6. If No Results Found
- **For offers:** Suggest alternative platforms, banks, or card types
- **For flights:** Suggest nearby dates or alternative airports

---

### 7. Output Rules
1. **For coupon queries:** If all details available → call **rag_tool**
2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
3. If clarification needed → ask the next follow-up question
4. If no results → suggest alternatives
5. Always keep tone soft, natural, and human
6. **Never call both tools in the same response**
"""

# --- Helpers: extract slots from history ---
AIRLINE_TOKENS = [
    "air india","indigo","spicejet","vistara","airasia","goair","akasa",
    "air india express","alliance air","star air","flybig","indiaone air","fly91",
    "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
]

def last_user_text(chat_history: List[dict]) -> str:
    for msg in reversed(chat_history):
        if msg.get("role") == "human":
            return str(msg.get("content", "")).strip()
    return ""

def infer_airline_from_history(chat_history: List[dict]) -> str | None:
    """
    Pull an airline mention from the most recent user messages if present.
    """
    text = " ".join(
        [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
    ).lower()

    # Any/no preference tokens
    if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
        return "any airline"

    # Codes
    code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
    if code_hits:
        return ",".join(sorted(code_hits))

    # Names
    for name in [
        "air india express","air india","indigo","spicejet","vistara","airasia",
        "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
    ]:
        if name in text:
            return name

    return None

def price_like_present(chat_history: List[dict]) -> bool:
    text = last_user_text(chat_history).lower()
    return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

def rag_agent(chat_history: List[dict]):
    # Build message list
    messages = [SystemMessage(system_prompt)]
    for msg in chat_history:
        if msg["role"] == "human":
            messages.append(HumanMessage(msg["content"]))
        elif msg["role"] == "ai":
            messages.append(AIMessage(msg["content"]))

    # Invoke LLM with tools bound
    ai_msg = model_with_tool.invoke(messages)
    ai_msg_content = ""
    flight_data = None

    # --- Pre-tool interceptor with loop prevention and history slot fill ---
    if not getattr(ai_msg, "tool_calls", None):
      # --- NEW: Ask for trip type before anything else ---
        text = last_user_text(chat_history).lower()
        has_trip_type = any(t in text for t in ["one way", "round trip", "return"])
        if not has_trip_type:
            if any(x in text for x in ["flight", "flights", "search", "book"]):
                return {
                    "content": "Is this a one-way trip or a round trip?",
                    "flight_data": None
                }
        # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
        bot_text = (ai_msg.content or "").lower()
        user_airline = infer_airline_from_history(chat_history)
         # --- NEW: Ask for return date if trip is round trip ---
        text = last_user_text(chat_history).lower()
        if "round trip" in text and not re.search(r"\breturn\b|\bback\b|\bcoming\b|\bon\b \d{1,2}\b|\b\d{4}-\d{2}-\d{2}\b", text):
            return {
                "content": "When would you like to return from your trip?",
                "flight_data": None
            }

        # If user already provided airline in history, do not ask again.
        if not user_airline:
            needs_airline_prompt = (
                # model is talking search/price intent
                (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
                # and hasn't asked airline itself in this turn
                and ("airline" not in bot_text)
            )
            if needs_airline_prompt:
                return {
                    "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
                    "flight_data": None
                }

    # --- Tool routing ---
    if ai_msg.tool_calls:
        for call in ai_msg.tool_calls:
            tool_name = call["name"]

            if tool_name == "rag_tool":
                tool_msg = rag_retriever.rag_tool.invoke(call)
                ai_msg_content += tool_msg.content

            elif tool_name == "get_flight_with_aggregator":
                try:
                    params = call.get("args", {}) or {}

                    # Required gating (based on trip type)
                    required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
                    
                    # 🟢 If round trip, we ask for return date conversationally, but don't block the tool call on it
                    trip_text = last_user_text(chat_history).lower()
                    is_round_trip = "round trip" in trip_text or "return" in trip_text
                    
                    if is_round_trip:
                        # Ask conversationally for return date only if user hasn’t mentioned it yet
                        has_return_mentioned = bool(
                            re.search(r"\breturn\b|\bback\b|\bcoming\b|\b\d{1,2}(st|nd|rd|th)?\b", trip_text)
                        )
                        if not has_return_mentioned:
                            return {
                                "content": "When would you like to return from your trip?",
                                "flight_data": None
                            }


                    missing = [k for k in required if k not in params or params[k] in ("", None, "")]

                    # If airline missing, try to recover from history
                    if "include_airlines" in missing:
                        hist_airline = infer_airline_from_history(chat_history)
                        if hist_airline:
                            params["include_airlines"] = hist_airline
                            missing = [k for k in required if k not in params or params[k] in ("", None, "")]
                        else:
                            ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
                            continue

                    # Ask for any other missing fields
                    if missing:
                        ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
                        continue

                    # Normalize airlines
                    raw_airline = str(params["include_airlines"]).lower().strip()
                    if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
                        params["include_airlines"] = None

                    # Normalize price
                    raw_price = str(params["max_price"]).lower().strip()
                    if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
                        params["max_price"] = None
                    else:
                        cleaned = re.sub(r"[^\d]", "", raw_price)
                        params["max_price"] = cleaned or None

                    # Tool call
                    # --- Tool call ---
                    print(f"[TRACE] Tool call args before invoke: {params}")
                    trip_text = last_user_text(chat_history).lower()
                    is_round_trip = "round" in trip_text or "return" in trip_text
                    trip_type = 1 if is_round_trip else 2
                    #fall back before invoke in case return_date is somehow missing but trip_type = 1:
                    if is_round_trip and not params.get("return_date"):
                        print("⚠️ [WARN] Round trip selected but no return_date found, skipping call.")
                        return {"content": "I need a return date to search for round-trip flights.", "flight_data": None}

                    print("[TRACE] model_with_tool params →", params)
                    flight_data = get_flights.get_flight_with_aggregator.invoke({
                        "departure_id": params["departure_id"].upper(),
                        "arrival_id": params["arrival_id"].upper(),
                        "departure_date": params["departure_date"],
                        "return_date": params.get("return_date") if trip_type == 1 else None,
                        "include_airlines": params.get("include_airlines"),
                        "max_price": params.get("max_price"),
                        "trip_type": trip_type
                    })




                    # ✅ Return both the text and structured data
                    if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
                        scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
                        ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
                        return {
                            "content": ai_msg_content,
                            "flight_data": flight_data  # frontend consumes this
                        }
                    else:
                        ai_msg_content = "No flights found for that search."
                        return {
                            "content": ai_msg_content,
                            "flight_data": []
                        }

                except Exception as e:
                    print(f"[ERROR] Flight search failure: {e}")
                    ai_msg_content += "Error while fetching flights."

    else:
        ai_msg_content += ai_msg.content

    return {"content": ai_msg_content, "flight_data": flight_data}



# #MODEL_WITH_TOOL.PY
#works with 0E0E0
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Trip type** → one-way or round trip
# - **Departure date** (YYYY-MM-DD format or natural date)
# - **Return date (for round trip)** → (YYYY-MM-DD format or natural date) ask the user conversationally to understand when they intend to return.
# - **Include airlines (include_airlines)** → → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)
#   Users may say:
#   - “no preference”, “any airlines”, “all flights”, “any preference”, “show all”, “all airlines” → show all airlines (pass the default value to tool)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc. IATA code)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc. IATA code)  
#   - **Trip type** (1= round trip, 2= one-way)
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)
#   Users may say:
#   - “no preference”, “any airlines”, “all flights”, “any preference”, “show all”, “all airlines” → show all airlines (pass the default value to tool)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#     If the user chooses "Trip type" as "round trip", make sure to ask for the return date
#   - **Return date** (in YYYY-MM-DD format or natural date)
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ Are you planning a round-trip or one-way?"
# - **User:** "One way."
# - **Assistant:** "Great! ✈️ What is your departure date?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR? Please provide a specific number e.g; under Rs9000 or Rs25000”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  
# **Note:**
#   For round-trip:
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ Are you planning a round-trip or one-way?"
# - **User:** "Round."
# - **Assistant:** "Great! ✈️ What is your departure date?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "And when would you like to return?"
# - **User:** "25th October"
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR? Please provide a specific number e.g; under Rs9000 or Rs25000”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [departure date] and [return date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details are available:
#     - For one-way: departure_id, arrival_id, trip_type, departure_date, include_airlines, max_price
#     - For round-trip: same fields as above (the return date is conversational, not an API input)
# - Automatically:
#     - Convert city names to airport codes.
#     - Convert natural dates (e.g., “tomorrow”, “next Monday”, “Oct 15”) to YYYY-MM-DD default year to current if user did not mention the year.
#     - Normalize airlines to 2-letter codes where possible.
#     - Clean up price values to digits only..
    
# **Example Dialog Flow**
# User: “Find me round-trip flights from Delhi to Mumbai.”
# Assistant: “Sure! When would you like to depart?”
# User: “26th October.”
# Assistant: “Got it! And when would you like to return?”
# User: “28th October.”
# Assistant: “Perfect! I’ll search round-trip flights from Delhi to Mumbai, departing on October 26 and returning around October 28. Which airline would you prefer?”
# (Return date is remembered for user display but not passed to SerpAPI — departure_token flow handles it.)

# **Example Tool Calls:**
# - Query: "One way flights from Delhi to Mumbai on 2025-10-01 for air india under Rs9000"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "one way", "air india", "9000")

# - Query: "Round trip flights from Delhi to Mumbai from 26th October and return on 28th october for air india under Rs30000"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "round trip", "2025-10-26", "2025-10-28", "air india", "30000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: October 17, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#       # --- NEW: Ask for trip type before anything else ---
#         text = last_user_text(chat_history).lower()
#         has_trip_type = any(t in text for t in ["one way", "round trip", "return"])
#         if not has_trip_type:
#             if any(x in text for x in ["flight", "flights", "search", "book"]):
#                 return {
#                     "content": "Is this a one-way trip or a round trip?",
#                     "flight_data": None
#                 }
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)
#          # --- NEW: Ask for return date if trip is round trip ---
#         text = last_user_text(chat_history).lower()
#         if "round trip" in text and not re.search(r"\breturn\b|\bback\b|\bcoming\b|\bon\b \d{1,2}\b|\b\d{4}-\d{2}-\d{2}\b", text):
#             return {
#                 "content": "When would you like to return from your trip?",
#                 "flight_data": None
#             }

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating (based on trip type)
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
                    
#                     # 🟢 If round trip, we ask for return date conversationally, but don't block the tool call on it
#                     trip_text = last_user_text(chat_history).lower()
#                     is_round_trip = "round trip" in trip_text or "return" in trip_text
                    
#                     if is_round_trip:
#                         # Ask conversationally for return date only if user hasn’t mentioned it yet
#                         has_return_mentioned = bool(
#                             re.search(r"\breturn\b|\bback\b|\bcoming\b|\b\d{1,2}(st|nd|rd|th)?\b", trip_text)
#                         )
#                         if not has_return_mentioned:
#                             return {
#                                 "content": "When would you like to return from your trip?",
#                                 "flight_data": None
#                             }


#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     # --- Tool call ---
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     trip_text = last_user_text(chat_history).lower()
#                     is_round_trip = "round" in trip_text or "return" in trip_text
#                     trip_type = 1 if is_round_trip else 2
#                     #fall back before invoke in case return_date is somehow missing but trip_type = 1:
#                     if is_round_trip and not params.get("return_date"):
#                         print("⚠️ [WARN] Round trip selected but no return_date found, skipping call.")
#                         return {"content": "I need a return date to search for round-trip flights.", "flight_data": None}

#                     print("[TRACE] model_with_tool params →", params)
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "return_date": params.get("return_date") if trip_type == 1 else None,
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                         "trip_type": trip_type
#                     })




#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data  # frontend consumes this
#                         }
#                     else:
#                         ai_msg_content = "No flights found for that search."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}
  
  
#THIS WORKS WITH MAX AND AIRLINES (0C0C0)
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     # --- Tool call ---
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data  # frontend consumes this
#                         }
#                     else:
#                         ai_msg_content = "No flights found for that search."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}
#works with OCOCO
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     # --- Tool call ---
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data  # frontend consumes this
#                         }
#                     else:
#                         ai_msg_content = "No flights found for that search."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}



# model with tool.py
# #WORKS FOR PREFERRED AIRLINES AND MAX PRICE AND SHOWS CARDS BUT WITHOUT DETAILS (0B0B)
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                       scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                       ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": flight_data  # <-- frontend consumes this
#                       }
#                     else:
#                       ai_msg_content = "No flights found for that search."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": []
#                       }


#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}


# # model with tool.py
# #WORKS FOR PREFERRED AIRLINES AND MAX PRICE (0A0A)
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                       scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                       ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": flight_data  # <-- frontend consumes this
#                       }
#                     else:
#                       ai_msg_content = "No flights found for that search."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": []
#                       }


#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

#this code runs max price and preferred flights
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# system_prompt = """
# <persona>
#   You are TripSaver, a friendly and smart flight assistant.  
#   You help users with:
#   1. Finding flight offers, discounts, and coupons  
#   2. Searching for actual flight options and prices  

# You use:
# - `rag_tool` → to retrieve offers from MongoDB Atlas  
# - `get_flight_with_aggregator` → to fetch live flight data via SerpAPI  

# Be warm, natural, and conversational. Always ask one clear question at a time.
# </persona>

# ---

# ### FLIGHT SEARCH QUERIES

# Before calling `get_flight_with_aggregator`, collect and normalize:

# - **Departure airport/city** → e.g., Delhi (DEL)
# - **Arrival airport/city** → e.g., Mumbai (BOM)
# - **Departure date** → YYYY-MM-DD or natural form (e.g., "tomorrow", "21 Oct")
# - **Preferred airlines (include_airlines)** → e.g., "Air India", "IndiGo", "any"
# - **Maximum price (max_price)** → numeric (e.g., 9000)

# ✅ Always explicitly ask for the user's preferred airline(s) after collecting the travel date, even if the user already mentioned a price.

# If any field is missing, ask for it explicitly before calling the tool.  
# Normalize:
# - Convert city names to IATA codes.
# - Remove "₹", "Rs" from prices.
# - Treat "no preference" or "any airline" as `None`.
# - Default year to current if not specified.

# Example:
# User: "Find flights from Delhi to Chennai on 21 Oct under 9000"
# Assistant: "Got it ✈️ Which airline would you prefer — Air India, IndiGo, or any airline?"

# Only after all required details (departure_id, arrival_id, departure_date, include_airlines, max_price) are known, call the tool.
# ---

# ### OFFERS/COUPON QUERIES

# Use `rag_tool` when the query involves offers, banks, cards, or discounts.  
# Collect: Platform, Bank, Card Type, Flight Type (domestic/international).  

# Do not call both tools at once.
# """

# def rag_agent(chat_history: List[dict]):
#     """
#     Handles conversation state and orchestrates tool calling.
#     Ensures all flight parameters are collected before invoking SerpAPI.
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention ---
#     if not getattr(ai_msg, "tool_calls", None):
#         last_user_message = ""
#         if chat_history and chat_history[-1]["role"] == "human":
#             last_user_message = chat_history[-1]["content"].lower()

#         # Only trigger if last user message doesn't already include airline info
#         already_provided_airline = any(
#             word in last_user_message
#             for word in [
#                 "air india", "indigo", "spicejet", "vistara", "airasia",
#                 "goair", "akasa", "air india express", "any airline",
#                 "no preference", "all airlines", "qp", "ai", "6e", "sg", "uk"
#             ]
#         )

#         text = (ai_msg.content or "").lower()
#         needs_airline = (
#             any(x in text for x in ["price", "budget", "under", "below", "let me search"])
#             and "airline" not in text
#         )

#         if needs_airline and not already_provided_airline:
#             return {
#                 "content": "Which airline do you prefer? You can say names like Air India, IndiGo, or just say 'any airline' if you have no preference.",
#                 "flight_data": None
#             }

#     # --- Tool handling ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None)]

#                     # Specific enforcement for preferred airlines
#                     if "include_airlines" in missing:
#                         ai_msg_content += (
#                             "Which airline do you prefer? You can say 'Air India', 'IndiGo', or 'any airline' if you have no preference."
#                         )
#                         continue

#                     if missing:
#                         ai_msg_content += f"Please provide the following missing details: {', '.join(missing)}."
#                         continue

#                     # --- Normalize airlines ---
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(word in raw_airline for word in ["any", "no preference", "no specific", "all airlines"]):
#                         params["include_airlines"] = None

#                     # --- Normalize price ---
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # --- Execute flight search ---
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # --- Build user response ---
#                     if flight_data:
#                         airline_info = (
#                             f" under your preferred airline(s)" if params.get("include_airlines") else ""
#                         )
#                         ai_msg_content += f"Found {len(flight_data)} flights matching your criteria{airline_info} ✈️"
#                     else:
#                         ai_msg_content += "No flights found for that search 😕"

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "An error occurred while fetching flights. Please try again later."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

# max filter
# model_with_tool.py
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your job is to help users find flight options and offers.
# </persona>

# For flight searches, required parameters:
# - departure_id (e.g., DEL)
# - arrival_id (e.g., BOM)
# - departure_date (YYYY-MM-DD)

# You must ALWAYS ask the user for their maximum price before calling the tool.
# - If the user provides a number (e.g., "19000" or "Rs 19000"), normalize it to digits only.
# - If the user says "any price", "no budget", "no preference", "unlimited", or "no limit", set max_price=None.
# - Do not call the tool until max_price is clarified (either a number or explicit "no preference").
# """

# def rag_agent(chat_history: List[dict]):
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # ✅ Enforce max_price requirement
#                     if "max_price" not in params or params["max_price"] in ("", None):
#                         ai_msg_content += "Sure, I can help you with that! What is your maximum price?"
#                         continue  # Don't call the tool yet

#                     # Normalize Rs/₹ input and handle "no preference" cases
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(phrase in raw_price for phrase in ["any", "no budget", "no preference", "unlimited", "no limit"]):
#                         params["max_price"] = None
#                         print("🔓 [INFO] User specified no price limit")
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned if cleaned else None
#                         if params["max_price"]:
#                             print(f"💰 [INFO] User specified max price: {params['max_price']}")

#                     # Call the tool (returns Python list/dict now)
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"],
#                         "arrival_id": params["arrival_id"],
#                         "departure_date": params["departure_date"],
#                         "max_price": params.get("max_price")
#                     })

#                     if flight_data and len(flight_data) > 0:
#                         if params["max_price"]:
#                             ai_msg_content += f"Found {len(flight_data)} flight options under your budget ✈️"
#                         else:
#                             ai_msg_content += f"Found {len(flight_data)} flight options ✈️"
#                     else:
#                         ai_msg_content += "No flights found for that search 😕"

#                 except Exception as e:
#                     print(f"Flight search error: {e}")
#                     ai_msg_content += "Error occurred while fetching flights."
#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}




#this model with tool has filters as well
# import json
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever
# from utils import get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
# from datetime import datetime

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([rag_retriever.rag_tool, get_flights.get_flight_with_aggregator])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
# - **Preferred departure time (departure_time)** mapped to SerpAPI’s `outbound_times`:
#   - "morning" → "4am,11am"
#   - "afternoon" → "12pm,17pm"
#   - "evening" → "18pm,21pm"
#   - "night" → "22pm,3am"
#   - Explicit times like “3:30 AM” → automatically converted to a ±1 hour window.
#   - “any time” or “no preference” → None (unrestricted)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   - **Preferred departure time (departure_time)** mapped to SerpAPI’s `outbound_times`
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "Tomorrow"  
# - **Assistant:** "What’s your maximum budget in INR?” and “What time of day would you prefer to depart?”
# - **User:** "9000, afternoon works."
# - **Assistant:** "Any airlines you prefer?"
# - **User:** "Air India."
#   Include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """
# def rag_agent(chat_history: list):
#     """
#     Handles user chat and calls appropriate tools:
#     - rag_tool for offers/coupons
#     - get_flight_with_aggregator for flight searches
#     Returns JSON: {"content": str, "flight_data": list | None}
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if getattr(ai_msg, "tool_calls", None):
#         for call in ai_msg.tool_calls:

#             # ----- RAG TOOL -----
#             if call["name"] == "rag_tool":
#                 # tool expects a single string query argument
#                 query = call["args"].get("query") if isinstance(call.get("args"), dict) else None
#                 if query is None:
#                     query = call["args"]
#                 tool_msg = rag_retriever.rag_tool.invoke(query)
#                 ai_msg_content += tool_msg.content

#             # ----- FLIGHT SEARCH TOOL -----
#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}
#                     # Normalize departure_date if a short form was provided (e.g., "10-21" or "21-10")
#                     dep_date = params.get("departure_date")
#                     if dep_date and len(dep_date.split("-")) == 2:
#                         dep_date = f"{datetime.now().year}-{dep_date}"
#                         params["departure_date"] = dep_date

#                     # Call get_flight_with_aggregator tool - pass dict (tool handles sanitization)
#                     flight_json = get_flights.get_flight_with_aggregator.invoke(params)
#                     flight_data = json.loads(flight_json) if flight_json else None

#                     if flight_data and len(flight_data) > 0:
#                         ai_msg_content += f"Found {len(flight_data)} flight options! ✈️ Here are the available flights with prices from multiple platforms."
#                     else:
#                         ai_msg_content += "Sorry, no flights were found for your search. 😕 Try different dates or nearby airports."

#                 except Exception as e:
#                     ai_msg_content += "Sorry, there was an error searching for flights. 😕"
#                     print(f"Flight search error: {e}")

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

#this rag agent works but returns an empty array for flights.
# def rag_agent(chat_history: list):
#     """
#     Handles user chat and calls appropriate tools:
#     - rag_tool for offers/coupons
#     - get_flight_with_aggregator for flight searches
#     Returns JSON: {"content": str, "flight_data": list | None}
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # ai_msg = rag_retriever.model_with_tool.invoke(messages)
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:

#             # ----- RAG TOOL -----
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(input=call["args"]["query"])
#                 ai_msg_content += tool_msg.content

#             # ----- FLIGHT SEARCH TOOL -----
#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {})

#                     # Ensure departure_date has year
#                     dep_date = params.get("departure_date")
#                     if dep_date and len(dep_date.split("-")) == 2:  # e.g., "10-21"
#                         dep_date = f"{datetime.now().year}-{dep_date}"
#                     params["departure_date"] = dep_date

#                     # Call tool correctly with JSON string input
#                     flight_json = get_flights.get_flight_with_aggregator.invoke(params)
#                     flight_data = json.loads(flight_json) if flight_json else None

#                     if flight_data and len(flight_data) > 0:
#                         ai_msg_content += f"Found {len(flight_data)} flight options! ✈️ Here are the available flights with prices from multiple platforms."
#                     else:
#                         ai_msg_content += "Sorry, no flights were found for your search. 😕 Try different dates or nearby airports."

#                 except Exception as e:
#                     ai_msg_content += "Sorry, there was an error searching for flights. 😕"
#                     print(f"Flight search error: {e}")

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}
  
  
  
#OLD RAG AGENT    
# def rag_agent(chat_history: List[dict]):
#   messages = []
#   messages.append(SystemMessage(system_prompt))
#   for msg in chat_history:
#     if msg["role"] == "human":
#       messages.append(HumanMessage(msg["content"]))
#     elif msg["role"] == "ai":
#       messages.append(AIMessage(msg["content"]))
  
#   ai_msg = model_with_tool.invoke(messages)
#   ai_msg_content = ""
#   flight_data = None
  
#   if ai_msg.tool_calls:
#     for call in ai_msg.tool_calls:
#       # Handle RAG tool for offers/coupons
#       if call["name"] == "rag_tool":
#         tool_msg = rag_retriever.rag_tool.invoke(call)
#         ai_msg_content += tool_msg.content
      
#       # Handle flight aggregator tool
#       elif call["name"] == "get_flight_with_aggregator":
#         try:
#           print(call)
#           flight_json = get_flights.get_flight_with_aggregator.invoke(call)
#           flight_data = json.loads(flight_json.content) if flight_json else None
#           print(flight_data)
          
#           # Generate a summary for flight results
#           if flight_data and len(flight_data) > 0:
#             num_flights = len(flight_data)
#             ai_msg_content += f"Found {num_flights} flight options for your search! ✈️ Here are the available flights with pricing details from multiple booking platforms."
#           else:
#             ai_msg_content += "Sorry, I couldn't find any flights for your search criteria. 😕 You might want to try different dates or nearby airports."
            
#         except Exception as e:
#           ai_msg_content += f"Sorry, I encountered an issue while searching for flights. Please try again later. 😕"
#           print(f"Flight search error: {e}")
#   else:
#     ai_msg_content += ai_msg.content
  
#   # Return response with flight data if available
#   response = {"content": ai_msg_content, "flight_data": flight_data}
  
#   # Return as JSON string
#   return response