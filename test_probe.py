import sys
import logging
from zeep import Client
from onvif import ONVIFCamera

logging.basicConfig(level=logging.DEBUG)

def main():
    if len(sys.argv) < 5:
        print("Usage: python test_probe.py <host> <port> <user> <pass>")
        sys.exit(1)
        
    host, port, user, password = sys.argv[1:5]
    print(f"Connecting to {host}:{port}")
    cam = ONVIFCamera(host, int(port), user, password)
    
    print("\nxaddrs populated by update_xaddrs():")
    for k, v in cam.xaddrs.items():
        print(f"  {k}: {v}")
        
    try:
        events_service = cam.create_events_service()
        print("\nSuccessfully created events_service!")
    except Exception as e:
        print(f"\nFailed to create events_service: {e}")
        return
        
    print("\nAttempting CreatePullPointSubscription...")
    try:
        req = {"InitialTerminationTime": "PT12S"}
        sub_resp = events_service.CreatePullPointSubscription(req)
        print("Success!", sub_resp)
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    main()
