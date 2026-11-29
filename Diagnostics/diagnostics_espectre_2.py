import asyncio
import aioesphomeapi

ESP_IP = "espectre-s3-2.local"

REFRESH_DIAGNOSTICS_KEY = 1427068895

KEYS = {
    979236524: "Traffic TX Rate",
    1451524159: "CSI Callback Rate",
    2741476505: "CSI Accepted Rate",
    925237606: "CSI Admitted Rate",
    3018686927: "CSI Filtered Rate",
    636507325: "CSI Missing Slot Rate",
    2524841787: "CSI Excess Rate",
    115301655: "CSI Stale Rate",
    1209293535: "CSI Out-of-order Rate",
    3455654463: "CSI Temporal Occupancy",
    641397298: "WiFi Channel",
    939579340: "WiFi RSSI",
    3421892797: "Movement Score",
}


async def main():
    api = aioesphomeapi.APIClient(
        ESP_IP,
        6053
    )

    print("Connecting...")
    await api.connect(login=True)
    print("Connected!")

    def state_callback(state):
        if state.key in KEYS:
            print(f"{KEYS[state.key]}: {state.state}")

    api.subscribe_states(state_callback)

    print("\nRefreshing diagnostics...\n")
    api.button_command(REFRESH_DIAGNOSTICS_KEY)

    try:
        while True:
            await asyncio.sleep(5)

            # Refresh diagnostics again every 5 seconds
            api.button_command(REFRESH_DIAGNOSTICS_KEY)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        await api.disconnect()


asyncio.run(main())
