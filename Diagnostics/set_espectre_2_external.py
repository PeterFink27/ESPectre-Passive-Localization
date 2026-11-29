import asyncio
import aioesphomeapi

HOST = "espectre-s3-2.local"
PORT = 6053

TRAFFIC_OWNERSHIP_KEY = 217169992

async def main():
    api = aioesphomeapi.APIClient(HOST, PORT)

    print("Connecting to ESP32 #2...")
    await api.connect(login=True)
    print("Connected!")

    print("Setting CSI Traffic Ownership to external...")
    api.select_command(
        TRAFFIC_OWNERSHIP_KEY,
        "internal"
    )

    await asyncio.sleep(2)

    print("Done.")
    await api.disconnect()

asyncio.run(main())
