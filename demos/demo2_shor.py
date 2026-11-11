#!/usr/bin/env python3
import _common as c
import democ

def main():
    bob, alice = democ.Bob(), democ.Alice()
    c.title("DEMO 2a - Harvest now, decrypt later (Shor)")
    print("Size of the hidden payload (256 B message + session key):")
    for s in democ.SCHEMES:
        p, _ = democ.seal(s, bob, alice)
        print(f"  {s:32} {len(democ.frame(p)):5d} B")
    print("\nWho can read the harvested message:")
    for k, v in democ.hndl_checks(bob, alice).items():
        print(f"  {k:58} {c.yes_no(v)}")
    print(f"\n{c.GREY}The hybrid holds because the attacker also needs the ML-KEM secret. Price: the payload grows.{c.END}")

if __name__ == "__main__":
    main()
