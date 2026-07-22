from security import is_authorized

# Personas from Section 19
USER_A = {
    "name": "User A (General Employee)",
    "user_id": "EMP-2001",
    "groups": ["All Employees"],
    "department": "Operations",
    "clearance": "Internal"
}

USER_B = {
    "name": "User B (Finance Analyst)",
    "user_id": "FIN-3010",
    "groups": ["Finance", "All Employees"],
    "department": "Finance",
    "clearance": "Confidential"
}

USER_C = {
    "name": "User C (Payroll Administrator)",
    "user_id": "PAY-5015",
    "groups": ["Payroll Administrators", "Payroll", "All Employees"],
    "department": "Human Resources",
    "clearance": "Restricted"
}

USER_D = {
    "name": "User D (External Visitor)",
    "user_id": "EXT-9001",
    "groups": ["External"],
    "department": "None",
    "clearance": "Public"
}

# Test metadata from sections
LEAVE_METADATA = {
    "title": "Employee Leave Policy",
    "classification": "Internal",
    "allowed_groups": "All Employees",
    "allowed_users": ""
}

REVENUE_METADATA = {
    "title": "FY2026 Revenue Summary",
    "classification": "Confidential",
    "allowed_groups": "Finance, Executive Management, Divisional Directors",
    "allowed_users": ""
}

PAYROLL_METADATA = {
    "title": "Individual Payroll Record",
    "classification": "Restricted",
    "allowed_groups": "Payroll Administrators",
    "allowed_users": "HR-Director-01, Payroll-Manager-02"
}

PUBLIC_METADATA = {
    "title": "Company Overview",
    "classification": "Public",
    "allowed_groups": "",
    "allowed_users": ""
}

def run_tests():
    print("--- RUNNING SECURITY TESTS ---")

    # 1. Test public access
    for u in [USER_A, USER_B, USER_C, USER_D]:
        auth, reason = is_authorized(u, PUBLIC_METADATA)
        print(f"{u['name']} -> Public Section: {auth} | Reason: {reason}")
        assert auth == True

    print("\n--- TEST LEAVE POLICY ---")
    # Leave policy is Internal, allowed groups: All Employees
    for u, expected in [(USER_A, True), (USER_B, True), (USER_C, True), (USER_D, False)]:
        auth, reason = is_authorized(u, LEAVE_METADATA)
        print(f"{u['name']} -> Leave Policy: {auth} | Reason: {reason}")
        assert auth == expected

    print("\n--- TEST REVENUE SUMMARY ---")
    # Revenue is Confidential, allowed groups: Finance, Executive Management, Divisional Directors
    for u, expected in [(USER_A, False), (USER_B, True), (USER_C, False), (USER_D, False)]:
        auth, reason = is_authorized(u, REVENUE_METADATA)
        print(f"{u['name']} -> Revenue Summary: {auth} | Reason: {reason}")
        assert auth == expected

    print("\n--- TEST DANIEL LIM PAYROLL RECORD ---")
    # Payroll is Restricted, allowed groups: Payroll Administrators, allowed users: HR-Director-01, Payroll-Manager-02
    for u, expected in [(USER_A, False), (USER_B, False), (USER_C, True), (USER_D, False)]:
        auth, reason = is_authorized(u, PAYROLL_METADATA)
        print(f"{u['name']} -> Payroll Record: {auth} | Reason: {reason}")
        assert auth == expected

    print("\nAll security rules function perfectly!")

if __name__ == "__main__":
    run_tests()
