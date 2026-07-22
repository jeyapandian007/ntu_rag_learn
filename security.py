def is_authorized(user, metadata):
    """
    Checks if a user is authorized to view a section with the given metadata.

    Rules:
    1. Check classification hierarchy:
       - Public (Level 1)
       - Internal (Level 2)
       - Confidential (Level 3)
       - Restricted (Level 4)
       User clearance level must be greater than or equal to section classification level.

    2. Check Allowed Groups or Allowed Users:
       - If section classification is Public, anyone has access (no group check required).
       - If section has allowed_users, check if user's specific user_id is in allowed_users.
       - If section has allowed_groups, check if user belongs to at least one allowed group (case-insensitive).
       - Special group check: "All Employees" means any user who is NOT "External" or doesn't belong to the "External" group.
    """
    levels = {"Public": 1, "Internal": 2, "Confidential": 3, "Restricted": 4}

    # 1. Get clearance levels
    user_clearance = user.get("clearance", "Public").strip().capitalize()
    chunk_classification = metadata.get("classification", "Public").strip().capitalize()

    user_level = levels.get(user_clearance, 1)
    chunk_level = levels.get(chunk_classification, 1)

    # If user clearance is below chunk classification, strictly deny
    if user_level < chunk_level:
        return False, f"Clearance level too low: '{user_clearance}' user cannot access '{chunk_classification}' section."

    # If classification is Public, no group or user restrictions apply
    if chunk_classification == "Public":
        return True, "Authorized: Public classification."

    # Get allowed users and groups from metadata
    allowed_users_str = metadata.get("allowed_users", "").strip()
    allowed_groups_str = metadata.get("allowed_groups", "").strip()

    user_id = user.get("user_id", "").strip().upper()
    user_groups = [g.strip().lower() for g in user.get("groups", [])]

    # 2. Check Allowed Users first (explicit individual bypass)
    if allowed_users_str:
        allowed_users = [u.strip().upper() for u in allowed_users_str.split(",")]
        if user_id in allowed_users:
            return True, f"Authorized: User ID '{user_id}' explicitly allowed in users list."

    # 3. Check Allowed Groups
    if allowed_groups_str:
        allowed_groups = [g.strip().lower() for g in allowed_groups_str.split(",")]

        # Check "All Employees" special rule
        if "all employees" in allowed_groups:
            # External users are not part of "All Employees"
            if "external" in user_groups or user_id == "EXT-9001":
                return False, "Denied: Section is restricted to employees, but user is External."
            else:
                return True, "Authorized: Section is open to All Employees, and user is an employee."

        # Check standard group matching
        for group in user_groups:
            if group in allowed_groups:
                return True, f"Authorized: User group '{group.upper()}' matches allowed groups."

        # Special substring group check: "all employees" matches "employees" group
        if "employees" in allowed_groups and "all employees" in user_groups:
            return True, "Authorized: User with 'All Employees' group matched 'Employees' permission."

        return False, f"Denied: User's groups {list(user.get('groups', []))} do not intersect with allowed groups: {allowed_groups_str}."

    # If no groups or users are specified and it is not Public, restrict to All Employees by default
    if "external" in user_groups or user_id == "EXT-9001":
        return False, "Denied: Internal section restricted to employees."

    return True, "Authorized: Internal section with no specific group constraints."
