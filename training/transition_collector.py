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

CSV_FILE = "training_data/transition_training_data.csv"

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
# CURRENT TRANSITION LABEL
# ============================================================

current_label = None
recording = True


# ============================================================
# CONNECT TO ONE ESP32
# ============================================================

async def monitor_device(device_name, hostname):

    api = aioesphomeapi.APIClient(
        hostname,
        6053
    )

    print(
        f"Connecting to {device_name} "
        f"({hostname})..."
    )

    try:

        await api.connect(login=True)

        print(
            f"{device_name}: Connected!"
        )

        # ----------------------------------------------------
        # FIND MOVEMENT SCORE ENTITY
        # ----------------------------------------------------

        entities, services = (
            await api.list_entities_services()
        )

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

        api.subscribe_states(
            state_callback
        )

        # Keep ESPHome connection alive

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
# WAIT FOR ALL ESP32s
# ============================================================

async def wait_for_sensors():

    print()
    print(
        "Waiting for all ESP32s to send data..."
    )

    while not all(
        received_first_value.values()
    ):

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
    print(
        "All ESP32s are reporting data."
    )


# ============================================================
# CREATE CSV IF NEEDED
# ============================================================

def prepare_csv():

    if os.path.exists(
        CSV_FILE
    ):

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

        writer = csv.writer(
            file
        )

        writer.writerow([
            "session_id",
            "timestamp",
            "elapsed_seconds",
            "esp32_1",
            "esp32_2",
            "esp32_3",
            "label",
            "bedroom_a_fan",
            "bedroom_b_fan",
        ])

    print(
        f"Created new dataset: "
        f"{CSV_FILE}"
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
# CHOOSE STARTING LOCATION
# ============================================================

def choose_starting_location():

    labels = {
        "1": "No_Movement",
        "2": "Hallway",
        "3": "Bedroom_A",
        "4": "Bathroom_A",
    }

    print()
    print(
        "Where will you START?"
    )
    print()

    print(
        "1 = No Movement / all tracked rooms empty"
    )

    print(
        "2 = Hallway"
    )

    print(
        "3 = Bedroom A"
    )

    print(
        "4 = Bathroom A"
    )

    print()

    while True:

        choice = input(
            "Selection: "
        ).strip()

        if choice in labels:

            return labels[
                choice
            ]

        print(
            "Invalid selection."
        )


# ============================================================
# HANDLE USER COMMANDS
# ============================================================

async def command_listener():

    global current_label
    global recording

    print()
    print("======================================")
    print("             CONTROLS")
    print("======================================")
    print()

    print(
        "When you CROSS into a new room:"
    )
    print()

    print(
        "n + ENTER = No Movement / all tracked rooms empty"
    )

    print(
        "h + ENTER = Hallway"
    )

    print(
        "b + ENTER = Bedroom A"
    )

    print(
        "r + ENTER = Bathroom A"
    )

    print()

    print(
        "q + ENTER = Stop recording"
    )

    print()

    while recording:

        # input() is blocking, so run it
        # outside the asyncio event loop.

        command = await asyncio.to_thread(
            input,
            ""
        )

        command = (
            command
            .strip()
            .lower()
        )

        # ----------------------------------------------------
        # NO MOVEMENT / ALL TRACKED ROOMS EMPTY
        # ----------------------------------------------------

        if command == "n":

            current_label = (
                "No_Movement"
            )

            print()
            print(
                ">>> ALL TRACKED ROOMS EMPTY"
            )
            print()

        # ----------------------------------------------------
        # HALLWAY
        # ----------------------------------------------------

        elif command == "h":

            current_label = (
                "Hallway"
            )

            print()
            print(
                ">>> ENTERED HALLWAY"
            )
            print()

        # ----------------------------------------------------
        # BEDROOM
        # ----------------------------------------------------

        elif command == "b":

            current_label = (
                "Bedroom_A"
            )

            print()
            print(
                ">>> ENTERED BEDROOM A"
            )
            print()

        # ----------------------------------------------------
        # BATHROOM
        # ----------------------------------------------------

        elif command == "r":

            current_label = (
                "Bathroom_A"
            )

            print()
            print(
                ">>> ENTERED BATHROOM A"
            )
            print()

        # ----------------------------------------------------
        # QUIT
        # ----------------------------------------------------

        elif command == "q":

            recording = False

            print()
            print(
                ">>> STOPPING RECORDING"
            )
            print()

            return

        else:

            print(
                "Unknown command. "
                "Use n, h, b, r, or q."
            )


# ============================================================
# COLLECT TRANSITION DATA
# ============================================================

async def collect_data(
    session_id,
    bedroom_a_fan,
    bedroom_b_fan
):

    global recording

    start_time = (
        asyncio.get_running_loop()
        .time()
    )

    sample_number = 0
    elapsed = 0.0

    print()
    print("======================================")
    print("          RECORDING STARTED")
    print("======================================")
    print()

    print(
        f"Session: {session_id}"
    )

    print(
        f"Starting label: "
        f"{current_label}"
    )

    print()

    print(
        "Physical apartment path:"
    )

    print()

    print(
        "Hallway <-> Bedroom A "
        "<-> Bathroom A"
    )

    print()

    print(
        "No_Movement means ALL tracked "
        "areas are empty."
    )

    print()

    print(
        "Press the room key + ENTER "
        "when you CROSS into that room."
    )

    print()

    while recording:

        # ----------------------------------------------------
        # TIME
        # ----------------------------------------------------

        loop = (
            asyncio.get_running_loop()
        )

        elapsed = (
            loop.time()
            - start_time
        )

        timestamp = (
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S.%f"
            )[:-3]
        )

        # ----------------------------------------------------
        # SENSOR READINGS
        # ----------------------------------------------------

        esp1 = latest_scores[
            "ESP32_1"
        ]

        esp2 = latest_scores[
            "ESP32_2"
        ]

        esp3 = latest_scores[
            "ESP32_3"
        ]

        label = current_label

        sample_number += 1

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        print(
            f"[{elapsed:6.1f}s] "
            f"ESP1: {esp1:.2f} | "
            f"ESP2: {esp2:.2f} | "
            f"ESP3: {esp3:.2f} | "
            f"{label}"
        )

        # ----------------------------------------------------
        # WRITE CSV
        # ----------------------------------------------------

        with open(
            CSV_FILE,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(
                file
            )

            writer.writerow([
                session_id,
                timestamp,
                round(
                    elapsed,
                    3
                ),
                esp1,
                esp2,
                esp3,
                label,
                bedroom_a_fan,
                bedroom_b_fan,
            ])

        # ----------------------------------------------------
        # WAIT
        # ----------------------------------------------------

        await asyncio.sleep(
            SAMPLE_INTERVAL
        )

    return (
        sample_number,
        elapsed
    )


# ============================================================
# MAIN
# ============================================================

async def main():

    global current_label
    global recording

    print()
    print("======================================")
    print(" ESPectre TRANSITION DATA COLLECTOR")
    print("======================================")
    print()

    # --------------------------------------------------------
    # STARTING LOCATION
    # --------------------------------------------------------

    current_label = (
        choose_starting_location()
    )

    # --------------------------------------------------------
    # FAN STATES
    # --------------------------------------------------------

    print()
    print(
        "Fan states:"
    )
    print()

    bedroom_a_fan = (
        ask_fan_state(
            "Bedroom A"
        )
    )

    bedroom_b_fan = (
        ask_fan_state(
            "Bedroom B"
        )
    )

    # --------------------------------------------------------
    # SESSION ID
    # --------------------------------------------------------

    session_id = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        + "_"
        + uuid.uuid4().hex[:6]
    )

    # --------------------------------------------------------
    # PREPARE CSV
    # --------------------------------------------------------

    print()

    prepare_csv()

    print()

    print(
        f"Session ID: "
        f"{session_id}"
    )

    print(
        f"Starting location: "
        f"{current_label}"
    )

    # --------------------------------------------------------
    # CONNECT ESP32s
    # --------------------------------------------------------

    tasks = []

    for (
        device_name,
        hostname
    ) in DEVICES.items():

        task = asyncio.create_task(
            monitor_device(
                device_name,
                hostname
            )
        )

        tasks.append(
            task
        )

    try:

        # ----------------------------------------------------
        # WAIT FOR REAL DATA
        # ----------------------------------------------------

        await wait_for_sensors()

        # ----------------------------------------------------
        # SHOW READINGS
        # ----------------------------------------------------

        print()
        print(
            "Current readings:"
        )

        print(
            f"ESP1: "
            f"{latest_scores['ESP32_1']:.2f} | "
            f"ESP2: "
            f"{latest_scores['ESP32_2']:.2f} | "
            f"ESP3: "
            f"{latest_scores['ESP32_3']:.2f}"
        )

        # ----------------------------------------------------
        # GET INTO STARTING POSITION
        # ----------------------------------------------------

        print()

        input(
            "Get into the starting state, "
            "then press ENTER to begin..."
        )

        recording = True

        # ----------------------------------------------------
        # RUN COLLECTION + COMMAND LISTENER
        # ----------------------------------------------------

        collector_task = (
            asyncio.create_task(
                collect_data(
                    session_id,
                    bedroom_a_fan,
                    bedroom_b_fan
                )
            )
        )

        command_task = (
            asyncio.create_task(
                command_listener()
            )
        )

        await command_task

        recording = False

        sample_number, duration = (
            await collector_task
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print()
        print("======================================")
        print("         RECORDING COMPLETE")
        print("======================================")
        print()

        print(
            f"Session ID: "
            f"{session_id}"
        )

        print(
            f"Samples recorded: "
            f"{sample_number}"
        )

        print(
            f"Duration: "
            f"{duration:.1f} seconds"
        )

        print(
            f"Saved to: "
            f"{CSV_FILE}"
        )

    finally:

        # ----------------------------------------------------
        # STOP ESP32 CONNECTIONS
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

        recording = False

        print()
        print()
        print(
            "Recording stopped."
        )

        print(
            f"Data saved to: "
            f"{CSV_FILE}"
        )