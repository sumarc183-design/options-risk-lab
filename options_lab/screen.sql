-- One source row holds a call and a put. Keep one primary exclusion per row.
CREATE TEMP TABLE eligible AS
WITH keyed AS (
    SELECT *, count(*) OVER (PARTITION BY quote_date, expire_date, strike) AS copies
    FROM quotes
)
SELECT *,
    CASE
        WHEN copies > 1 THEN 'duplicate_key'
        WHEN early_close THEN 'early_close'
        WHEN isodow(expire_date)=5 AND day(expire_date) BETWEEN 15 AND 21 THEN 'third_friday'
        WHEN expire_date - quote_date NOT BETWEEN 7 AND 90 THEN 'maturity'
        WHEN abs(strike / spot - 1) > 0.10 + 1e-12 THEN 'moneyness'
    END AS exclusion
FROM keyed;

CREATE TEMP TABLE legs AS
SELECT quote_date, expire_date, strike, cp, bid, ask,
    CASE
        WHEN bid IS NULL OR ask IS NULL OR NOT isfinite(bid) OR NOT isfinite(ask) THEN 'missing'
        WHEN bid <= 0 OR ask <= 0 THEN 'nonpositive'
        WHEN bid > ask THEN 'crossed'
        WHEN bid > if(cp='C',spot,strike) + 1e-8 THEN 'price_bound'
        WHEN ask-bid > 0.20 * (ask+bid)/2 + 1e-8 THEN 'wide_spread'
    END AS issue
FROM eligible, LATERAL (VALUES ('C', c_bid, c_ask), ('P', p_bid, p_ask)) AS side(cp,bid,ask)
WHERE exclusion IS NULL;

-- Adjacent strikes need not be equally spaced. Use tradable sides of each quote.
CREATE TEMP TABLE verticals AS
WITH neighbors AS (
    SELECT *, strike-lag(strike) OVER w AS left_gap, lead(strike) OVER w-strike AS right_gap,
        lag(bid) OVER w AS prev_bid, lag(ask) OVER w AS prev_ask, lead(ask) OVER w AS next_ask
    FROM legs WHERE issue IS NULL
    WINDOW w AS (PARTITION BY quote_date,expire_date,cp ORDER BY strike)
)
SELECT quote_date, expire_date,
    bool_or(if(cp='C',bid-prev_ask,prev_bid-ask) > 1e-8) AS monotonicity,
    bool_or(if(cp='C',prev_bid-ask,bid-prev_ask) > left_gap + 1e-8) AS slope,
    bool_or(bid > (prev_ask*right_gap + next_ask*left_gap)/(left_gap+right_gap) + 1e-8) AS convexity
FROM neighbors GROUP BY quote_date, expire_date;

CREATE TEMP TABLE candidates AS
SELECT q.*, c.issue AS call_issue, p.issue AS put_issue
FROM eligible q
LEFT JOIN (SELECT * FROM legs WHERE cp='C') c USING (quote_date, expire_date, strike)
LEFT JOIN (SELECT * FROM legs WHERE cp='P') p USING (quote_date, expire_date, strike);

CREATE TEMP TABLE paired AS
SELECT quote_date, expire_date, strike, c_bid-p_ask AS lo, c_ask-p_bid AS hi
FROM candidates WHERE exclusion IS NULL AND call_issue IS NULL AND put_issue IS NULL;

-- Intersect all constraints on D for lo <= A - D*K <= hi with D in [0,1].
CREATE TEMP TABLE slices AS
WITH bounds AS (
    SELECT x.quote_date,x.expire_date,
           greatest(0,max((x.lo-y.hi)/(y.strike-x.strike))) AS discount_min,
           least(1,min((x.hi-y.lo)/(y.strike-x.strike))) AS discount_max
    FROM paired x JOIN paired y
        ON x.quote_date=y.quote_date AND x.expire_date=y.expire_date AND x.strike<y.strike
    GROUP BY x.quote_date,x.expire_date
), sizes AS (
    SELECT quote_date,expire_date,count(*) AS strikes FROM paired GROUP BY quote_date,expire_date
), flags AS (
    SELECT *, discount_min > discount_max + 1e-8 AS parity
    FROM sizes JOIN verticals USING (quote_date,expire_date)
    LEFT JOIN bounds USING (quote_date,expire_date)
), assessed AS (
    SELECT *, CASE
        WHEN strikes < 10 THEN 'thin_slice'
        WHEN monotonicity THEN 'monotonicity'
        WHEN slope THEN 'slope'
        WHEN convexity THEN 'convexity'
        WHEN parity THEN 'parity'
    END AS slice_issue FROM flags
)
SELECT *, countif(slice_issue IS NULL) OVER (PARTITION BY quote_date) AS usable_expiries
FROM assessed;

CREATE TEMP TABLE reviewed AS
SELECT q.* EXCLUDE (copies,exclusion),
       coalesce(exclusion, 'call_' || call_issue, 'put_' || put_issue, slice_issue,
                CASE WHEN usable_expiries < 3 THEN 'thin_session' END, 'kept') AS decision
FROM candidates q LEFT JOIN slices USING (quote_date,expire_date);

CREATE TEMP VIEW clean AS
SELECT * EXCLUDE (call_issue,put_issue,decision), (c_bid+c_ask)/2 AS c_mid, (p_bid+p_ask)/2 AS p_mid,
       expire_date-quote_date AS calendar_days
FROM reviewed WHERE decision='kept';
