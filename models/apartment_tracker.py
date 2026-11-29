import asyncio
import csv
import os
import uuid
from datetime import datetime

import aioesphomeapi


# ============================================================
# CONFIGURATION
# ============================================================

DEVICES = {
    "ESP32_1": "espectre-s3.local",
    "ESP32_2": "espectre-s3-2.local",
    "ESP32_3": "espectre-s3-3.local",
}

CSV_FILE = "training_data/apartment_training_data.csv"

SAMPLE_INTERVAL = 0.5


# ============================================================
# LATEST SENSOR VALUES
# ============================================================

latest_scores = {
    "ESP32_1": 0.0,
    "ESP32_2": 0.0,
    "ESP32_3": 0.0,
}

received_first_value = {
    "ESP32_1": False,
    "ESP32_2": False,
    "ESP32_3": False,
}


# ============================================================
# CONNECT TO ONE ESP32
# ============================================================

async def monitor_device(device_name, hostname):

    api = aioesphomeapi.APIClient(
        hostname,
        6053
    )

    print(f"Connecting to {device_name} ({hostname})...")

    try:
        await api.connect(login=True)

        print(f"{device_name}: Connected!")

        # ----------------------------------------------------
        # FIND MOVEMENT SCORE ENTITY
        # ----------------------------------------------------

        entities, services = await api.list_entities_services()

        movement_key = None

        for entity in entities:

            if entity.name.lower() == "movement score":

                movement_key = entity.key
                break

        if movement_key is None:

            print(
                f"{device_name}: ERROR - "
                f"Movement Score not found"
            )

            return

        print(
            f"{device_name}: Movement Score found "
            f"(key={movement_key})"
        )

        # ----------------------------------------------------
        # RECEIVE SENSOR UPDATES
        # ----------------------------------------------------

        def state_callback(state):

            if state.key == movement_key:

                latest_scores[device_name] = float(
                    state.state
                )

                received_first_value[device_name] = True

        api.subscribe_states(state_callback)

        # Keep connection alive
        while True:

            await asyncio.sleep(1)

    except asyncio.CancelledError:

        pass

    except Exception as e:

        print(
            f"{device_name}: ERROR - {e}"
        )

    finally:

        try:
            await api.disconnect()
        except Exception:
            pass


# ============================================================
# WAIT UNTIL ALL ESP32s HAVE DATA
# ============================================================

async def wait_for_sensors():

    print()
    print("Waiting for all ESP32s to send data...")

    while not all(received_first_value.values()):

        missing = [
            device
            for device, received
            in received_first_value.items()
            if not received
        ]

        print(
            "Still waiting for: "
            + ", ".join(missing)
        )

        await asyncio.sleep(1)

    print()
    print("All ESP32s are reporting data.")


# ============================================================
# CREATE CSV IF NEEDED
# ============================================================

def prepare_csv():

    if os.path.exists(CSV_FILE):

        print(
            f"Adding data to existing dataset: "
            f"{CSV_FILE}"
        )

        return

    with open(
        CSV_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "session_id",
            "timestamp",
            "esp32_1",
            "esp32_2",
            "esp32_3",
            "label",
            "bedroom_a_fan",
            "bedroom_b_fan",
        ])

    print(
        f"Created new dataset: {CSV_FILE}"
    )


# ============================================================
# CHOOSE MOVEMENT LOCATION
# ============================================================

def choose_location():

    labels = {
        "0": "No_Movement",
        "1": "Bedroom_A",
        "2": "Bathroom_A",
        "3": "Hallway",
        "4": "Bathroom_B",
        "5": "Bedroom_B",
    }

    print()
    print("What are you recording?")
    print()
    print("0 = No Movement")
    print("1 = Bedroom A Movement")
    print("2 = Bathroom A Movement")
    print("3 = Hallway Movement")
    print("4 = Bathroom B Movement")
    print("5 = Bedroom B Movement")
    print()

    while True:

        choice = input(
            "Selection: "
        ).strip()

        if choice in labels:

            return labels[choice]

        print(
            "Invalid selection. Try again."
        )


# ============================================================
# ASK FAN STATE
# ============================================================

def ask_fan_state(fan_name):

    while True:

        answer = input(
            f"{fan_name} fan on? (y/n): "
        ).strip().lower()

        if answer == "y":
            return 1

        if answer == "n":
            return 0

        print(
            "Please enter y or n."
        )


# ============================================================
# COLLECT TRAINING DATA
# ============================================================

async def collect_data(
    session_id,
    label,
    bedroom_a_fan,
    bedroom_b_fan
):

    print()
    print("======================================")
    print("          RECORDING STARTED")
    print("======================================")
    print()
    print(f"Session: {session_id}")
    print(f"Label:   {label}")
    print(
        f"Bedroom A fan: "
        f"{'ON' if bedroom_a_fan else 'OFF'}"
    )
    print(
        f"Bedroom B fan: "
        f"{'ON' if bedroom_b_fan else 'OFF'}"
    )
    print()
    print(
        "Press Control+C when finished."
    )
    print()

    sample_number = 0

    while True:

        # ----------------------------------------------------
        # CURRENT TIME
        # ----------------------------------------------------

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )[:-3]

        # ----------------------------------------------------
        # GET CURRENT SENSOR VALUES
        # ----------------------------------------------------

        esp1 = latest_scores["ESP32_1"]
        esp2 = latest_scores["ESP32_2"]
        esp3 = latest_scores["ESP32_3"]

        sample_number += 1

        # ----------------------------------------------------
        # DISPLAY SAMPLE
        # ----------------------------------------------------

        print(
            f"[{timestamp}] "
            f"ESP1: {esp1:.2f} | "
            f"ESP2: {esp2:.2f} | "
            f"ESP3: {esp3:.2f} | "
            f"{label}"
        )

        # ----------------------------------------------------
        # SAVE SAMPLE
        # ----------------------------------------------------

        with open(
            CSV_FILE,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                session_id,
                timestamp,
                esp1,
                esp2,
                esp3,
                label,
                bedroom_a_fan,
                bedroom_b_fan,
            ])

        # ----------------------------------------------------
        # WAIT BEFORE NEXT SAMPLE
        # ----------------------------------------------------

        await asyncio.sleep(
            SAMPLE_INTERVAL
        )


# ============================================================
# MAIN
# ============================================================

async def main():

    print()
    print("======================================")
    print(" APARTMENT MOVEMENT DATA COLLECTOR")
    print("======================================")

    # --------------------------------------------------------
    # GET LABEL
    # --------------------------------------------------------

    label = choose_location()

    # --------------------------------------------------------
    # GET ENVIRONMENT CONDITIONS
    # --------------------------------------------------------

    print()
    print("Fan states:")
    print()

    bedroom_a_fan = ask_fan_state(
        "Bedroom A"
    )

    bedroom_b_fan = ask_fan_state(
        "Bedroom B"
    )

    # --------------------------------------------------------
    # CREATE UNIQUE SESSION ID
    # --------------------------------------------------------

    session_id = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        + "_"
        + uuid.uuid4().hex[:6]
    )

    # --------------------------------------------------------
    # PREPARE DATASET
    # --------------------------------------------------------

    print()

    prepare_csv()

    print()
    print(
        f"Session ID: {session_id}"
    )

    # --------------------------------------------------------
    # START ESP32 CONNECTIONS
    # --------------------------------------------------------

    tasks = []

    for device_name, hostname in DEVICES.items():

        task = asyncio.create_task(
            monitor_device(
                device_name,
                hostname
            )
        )

        tasks.append(task)

    try:

        # ----------------------------------------------------
        # WAIT FOR REAL SENSOR VALUES
        # ----------------------------------------------------

        await wait_for_sensors()

        # ----------------------------------------------------
        # SHOW CURRENT READINGS
        # ----------------------------------------------------

        print()
        print("Current readings:")

        print(
            f"ESP1: "
            f"{latest_scores['ESP32_1']:.2f} | "
            f"ESP2: "
            f"{latest_scores['ESP32_2']:.2f} | "
            f"ESP3: "
            f"{latest_scores['ESP32_3']:.2f}"
        )

        # ----------------------------------------------------
        # WAIT FOR USER
        # ----------------------------------------------------

        print()

        input(
            "Get into position, then press ENTER "
            "to begin recording..."
        )

        # ----------------------------------------------------
        # START RECORDING
        # ----------------------------------------------------

        await collect_data(
            session_id,
            label,
            bedroom_a_fan,
            bedroom_b_fan
        )

    finally:

        # ----------------------------------------------------
        # STOP ESP32 TASKS
        # ----------------------------------------------------

        for task in tasks:
            task.cancel()

        await asyncio.gather(
            *tasks,
            return_exceptions=True
        )


# ============================================================
# START PROGRAM
# ============================================================

if __name__ == "__main__":

    try:

        asyncio.run(
            main()
        )

    except KeyboardInterrupt:

        print()
        print()
        print("Recording stopped.")
        print(
            f"Data saved to: {CSV_FILE}"
        )