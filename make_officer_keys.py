"""Create one secret key per officer.

    python make_officer_keys.py OFFICER-01 OFFICER-02 OFFICER-03

Prints
  * the OFFICER_KEYS value to paste into the server's environment (Render ->
    Environment), and
  * each officer's own key, to hand over privately (never by public chat, never
    committed to git).

The server only stores what you paste into its environment; this script keeps
nothing. Losing a key means generating a new one and updating OFFICER_KEYS.
"""
import re
import secrets
import sys


def main(names):
    if not names:
        print(__doc__)
        return 1
    bad = [n for n in names if not re.fullmatch(r"[A-Za-z0-9._@-]{1,64}", n)]
    if bad or len(set(names)) != len(names):
        print("Officer IDs must be unique and use only letters, digits and . _ @ -  (max 64).",
              "Problem with:", ", ".join(bad) or "duplicate names")
        return 1

    keys = {name: secrets.token_urlsafe(24) for name in names}      # 192 bits each
    print("1) Paste this as the OFFICER_KEYS environment variable on the server:\n")
    print(",".join(f"{name}:{key}" for name, key in keys.items()))
    print("\n2) Give each officer ONLY their own key, privately:\n")
    for name, key in keys.items():
        print(f"   {name:<20} {key}")
    print("\nNobody can rule in another officer's name: the server reads the officer's"
          "\nidentity from the key, not from what is typed on the page.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
