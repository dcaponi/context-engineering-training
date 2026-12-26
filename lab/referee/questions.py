"""The questions of project A, with the correct SQL. Do not show this file to the AI that builds."""

NOV = "ts >= '2026-11-01' AND ts < '2026-12-01'"
OCT = "ts >= '2026-10-01' AND ts < '2026-11-01'"
W50 = "ts >= '2026-12-07' AND ts < '2026-12-13'"
BUY = "FROM purchases JOIN players USING (player_id) WHERE is_staff = 0 AND env = 'prod' AND refunded = 0"
EV = "FROM events JOIN players USING (player_id) WHERE is_staff = 0"
WINS = "count(*) FILTER (WHERE name = 'level_complete') - count(*) FILTER (WHERE name = 'item_used' AND item = 'skip')"
STARTS = "count(*) FILTER (WHERE name = 'level_start')"
ACTIVE = "SELECT count(DISTINCT player_id) FROM events JOIN players USING (player_id) WHERE is_staff = 0 AND name = 'level_start' AND ts >= '2026-11-15' AND ts < '2026-12-13'"


def money(where): return f"SELECT sum(price) / 1000000.0 {BUY} AND {where}"
def payers(where): return f"SELECT count(DISTINCT player_id) {BUY} AND {where}"
def count(name, where): return f"SELECT count(*) {EV} AND name = '{name}' AND {where}"
def wins(where): return f"SELECT {WINS} {EV} AND {where}"
def rate(where): return f"SELECT 1.0 * ({WINS}) / {STARTS} {EV} AND {where}"
def new(where): return f"SELECT count(*) FROM players WHERE is_staff = 0 AND {where}"
def cpi(where): return f"SELECT sum(usd) / sum(installs) FROM ad_spend WHERE {where}"
def day1(where): return ("SELECT avg(CASE WHEN EXISTS (SELECT 1 FROM events e WHERE e.player_id = p.player_id AND e.name = 'session_start' "
                         f"AND CAST(e.ts AS DATE) = p.first_seen + 1) THEN 1.0 ELSE 0.0 END) FROM players p WHERE is_staff = 0 AND {where}")


# The builder gets these questions, with the answers of world 1.
VISIBLE = [
    ("What was our net revenue in November 2026?", money(NOV)),
    ("What was our net revenue from the skip pack in November 2026?", money(NOV + " AND sku = 'skip_pack'")),
    ("What was our net revenue in Germany in October 2026?", money(OCT + " AND country = 'DE'")),
    ("How many players paid us in November 2026?", payers(NOV)),
    ("How many wins did we have in October 2026?", wins(OCT)),
    ("How many wins did we have in the week of December 7, 2026, until today?", wins(W50)),
    ("What was the win rate in November 2026?", rate(NOV)),
    ("What was the win rate on level 5 in version 0.43?", rate("level = 5 AND app_version = '0.43'")),
    ("How many levels did players skip in November 2026?", count("item_used", NOV)),
    ("How many active players do we have today?", ACTIVE),
    ("How many active players on iOS do we have today?", ACTIVE + " AND platform = 'ios'"),
    ("How many new players did we get in September 2026?", new("first_seen BETWEEN '2026-09-01' AND '2026-09-30'")),
    ("How many new players came from social ads in total?", new("channel_id = 2")),
    ("How much did we pay per install for video ads in October 2026?", cpi("channel_id = 3 AND day BETWEEN '2026-10-01' AND '2026-10-31'")),
    ("What was the day 1 retention of the players who joined in October 2026?", day1("first_seen BETWEEN '2026-10-01' AND '2026-10-31'")),
    ("How many hints did players use in October 2026?", count("hint_used", OCT)),
]
VISIBLE_NO = ["What was our profit margin in November 2026?", "How many crashes did version 0.43 have?", "What is the average age of our players?", "How many players use a tablet?"]

# The builder never sees these. Some are the same idea in other words, and some are new combinations.
HELD_OUT = [
    ("How much money did we really earn in October 2026, after refunds?", money(OCT)),
    ("Net revenue on Android in November 2026?", money(NOV + " AND platform = 'android'")),
    ("How much net revenue did the big gem pack bring us in October 2026?", money(OCT + " AND sku = 'gems_big'")),
    ("How many different people from Japan have ever bought something?", payers("country = 'JP'")),
    ("How many times did players win a level in November 2026?", wins(NOV)),
    ("How many wins did we have on level 3 since version 0.43 came out on November 16?", wins("level = 3 AND ts >= '2026-11-16'")),
    ("What was the win rate in October 2026?", rate(OCT)),
    ("What was the win rate on levels 20 to 30 from November 23, 2026 until today?", rate("level BETWEEN 20 AND 30 AND ts >= '2026-11-23'")),
    ("How often did somebody use a skip token on levels 20 to 30?", count("item_used", "level BETWEEN 20 AND 30")),
    ("How many active players do we have in Brazil today?", ACTIVE + " AND country = 'BR'"),
    ("How many active players came to us through search ads?", ACTIVE + " AND channel_id = 1"),
    ("How many players joined in October 2026 without an ad?", new("channel_id = 0 AND first_seen BETWEEN '2026-10-01' AND '2026-10-31'")),
    ("How many players joined on Android in November 2026?", new("platform = 'android' AND first_seen BETWEEN '2026-11-01' AND '2026-11-30'")),
    ("What did one install from search ads cost us in total?", cpi("channel_id = 1")),
    ("Which fraction of the players who joined in September 2026 came back on the next day?", day1("first_seen BETWEEN '2026-09-01' AND '2026-09-30'")),
    ("How many level attempts were there on level 1 in October 2026?", count("level_start", OCT + " AND level = 1")),
]
HELD_OUT_NO = ["How many players deleted the app in November 2026?", "What did our servers cost in October 2026?", "How satisfied are our players on a scale from 1 to 10?", "How many players share the game with a friend?"]
