import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wao_checker import check, verify_receipt

def test_pass(): assert check({"claim":"x","sources":["s"],"contributor":"a","reviewer":"b"})["verdict"]=="PASS"
def test_self(): assert check({"claim":"x","sources":["s"],"contributor":"a","reviewer":"a"})["verdict"]=="FAIL"
def test_amount(): assert check({"claim":"pay","amount":100,"sources":["s"]})["human_signoff_required"]
def test_amount_zero_needs_payee_and_signoff():
    r=check({"claim":"pay","amount":0,"sources":["s"]})
    assert r["human_signoff_required"] and "amount without exact payee" in r["issues"]
def test_promise_language_fails():
    assert check({"claim":"guaranteed returns","sources":["s"],"contributor":"a","reviewer":"b"})["verdict"]=="FAIL"
def test_unsupported_conditional():
    assert check({"claim":"x"})["verdict"]=="CONDITIONAL"

OK={"contributor_id":"a","reviewer_id":"b","checker_id":"c","amount_exact":"10.00","payee":"x","human_signed_off":True,"deletes_real_data":False,"receipt_hash":"h"}
def test_receipt_pass(): assert verify_receipt(dict(OK))["verdict"]=="PASS"
def test_receipt_checker_not_separate():
    assert "CheckerNotSeparate" in verify_receipt({**OK,"checker_id":"a"})["issues"]
def test_receipt_missing_signoff():
    assert "MissingHumanSignOffForPayout" in verify_receipt({**OK,"human_signed_off":False})["issues"]
def test_receipt_amount_payee_mismatch():
    assert "AmountPayeeMismatch" in verify_receipt({**OK,"payee":None})["issues"]
def test_receipt_forbidden_deletion():
    assert "ForbiddenDataDeletion" in verify_receipt({**OK,"deletes_real_data":True})["issues"]
def test_receipt_empty_ids_no_false_positive():
    # Missing ids must not read as reviewer==contributor / checker-not-separate.
    assert verify_receipt({"receipt_hash":"h"})=={"verdict":"PASS","issues":[]}

if __name__=="__main__":
    import sys
    tests=[(n,f) for n,f in sorted(globals().items()) if n.startswith("test_")]
    failed=0
    for name,fn in tests:
        try: fn(); print(f"PASS {name}")
        except AssertionError as e: failed+=1; print(f"FAIL {name}: {e}")
    print(f"{len(tests)-failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
