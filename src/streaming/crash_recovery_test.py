from contextlib import closing
from pathlib import Path
import json
import sqlite3
import tempfile
import time
import uuid

from confluent_kafka import (
    Consumer,
    KafkaException,
    TopicPartition
)

TOPIC = "dataflow-reliability-test-v1"

# Unique group for this isolated test
GROUP_ID = f"dataflow-crash-lab-{uuid.uuid4().hex[:12]}"

BROKER = "127.0.0.1:9092"

print("\n========== KAFKA CRASH RECOVERY TEST ==========")
print("Topic:", TOPIC)
print("Test consumer group:", GROUP_ID)


class SimulatedInterruption(Exception):
    pass


def new_consumer():
    consumer = Consumer({
        "bootstrap.servers": BROKER,
        "broker.address.family": "v4",
        "group.id": GROUP_ID,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False
    })

    consumer.subscribe([TOPIC])
    return consumer


def read_message(consumer, timeout=30):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        message = consumer.poll(1.0)

        if message is None:
            continue

        if message.error():
            raise KafkaException(message.error())

        return message

    raise TimeoutError(
        "No Kafka message received. Check Kafka connectivity "
        "and topic retention."
    )


def message_identity(message):
    return (
        message.topic(),
        message.partition(),
        message.offset()
    )


def insert_event(db, message):
    event = json.loads(
        message.value().decode("utf-8")
    )

    timestamp = event["timestamp"]
    load = float(event["actual_load_mw"])

    with db:
        result = db.execute(
            """
            INSERT OR IGNORE INTO processed_events (
                topic,
                partition_id,
                kafka_offset,
                event_timestamp,
                actual_load_mw
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                message.topic(),
                message.partition(),
                message.offset(),
                timestamp,
                load
            )
        )

    return result.rowcount == 1


def count_records(db):
    return db.execute(
        "SELECT COUNT(*) FROM processed_events"
    ).fetchone()[0]


# Temporary database is deleted automatically after test.
with tempfile.TemporaryDirectory(
    prefix="dataflow-crash-lab-"
) as temporary_directory:

    DB_PATH = (
        Path(temporary_directory) / "recovery_test.db"
    )

    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute("""
            CREATE TABLE processed_events (
                topic TEXT NOT NULL,
                partition_id INTEGER NOT NULL,
                kafka_offset INTEGER NOT NULL,
                event_timestamp TEXT NOT NULL,
                actual_load_mw REAL NOT NULL,
                PRIMARY KEY (
                    topic,
                    partition_id,
                    kafka_offset
                )
            )
        """)
        db.commit()

        # =====================================
        # TEST 1: INTERRUPTION BEFORE DB SAVE
        # =====================================

        print("\nTEST 1: Before SQLite save")

        consumer = new_consumer()

        try:
            message1 = read_message(consumer)

            original_id = message_identity(message1)

            print("Received event:", original_id)

            # Simulate failure before storing anything.
            raise SimulatedInterruption(
                "Interrupted before database save"
            )

        except SimulatedInterruption as error:
            print("Simulated:", error)

        finally:
            consumer.close()

        assert count_records(db) == 0

        print("Database records:", count_records(db))
        print("Test 1: PASSED")

        # =====================================
        # TEST 2: INTERRUPTION AFTER DB SAVE
        # BUT BEFORE KAFKA COMMIT
        # =====================================

        print("\nTEST 2: After SQLite save, before Kafka commit")

        consumer = new_consumer()

        try:
            message2 = read_message(consumer)

            second_id = message_identity(message2)

            if second_id != original_id:
                raise AssertionError(
                    "Kafka did not replay the original event"
                )

            inserted = insert_event(db, message2)

            assert inserted is True
            assert count_records(db) == 1

            print("Event replayed:", second_id)
            print("Database records:", count_records(db))

            # Database is saved, but Kafka is not committed.
            raise SimulatedInterruption(
                "Interrupted after SQLite commit "
                "but before Kafka offset commit"
            )

        except SimulatedInterruption as error:
            print("Simulated:", error)

        finally:
            consumer.close()

        assert count_records(db) == 1

        print("Test 2: PASSED")

        # =====================================
        # TEST 3: REPLAY AND IDEMPOTENT RECOVERY
        # =====================================

        print("\nTEST 3: Restart and recover")

        consumer = new_consumer()

        try:
            message3 = read_message(consumer)

            third_id = message_identity(message3)

            if third_id != original_id:
                raise AssertionError(
                    "Expected the original uncommitted event"
                )

            inserted_again = insert_event(
                db,
                message3
            )

            # PRIMARY KEY must prevent duplicate storage.
            assert inserted_again is False
            assert count_records(db) == 1

            # The database already contains the event,
            # so it is now safe to acknowledge the offset.
            consumer.commit(
                message=message3,
                asynchronous=False
            )

            committed = consumer.committed([
                TopicPartition(
                    message3.topic(),
                    message3.partition()
                )
            ])

            expected_offset = message3.offset() + 1

            if committed[0].offset != expected_offset:
                raise AssertionError(
                    "Committed Kafka offset is incorrect"
                )

            print("Replayed event:", third_id)
            print("Duplicate inserted:", inserted_again)
            print("Database records:", count_records(db))
            print("Committed next offset:", expected_offset)

        finally:
            consumer.close()

        print("Test 3: PASSED")

        print("\n========== RECOVERY SUMMARY ==========")
        print("Interruption before SQLite save: PASSED")
        print("Interruption after SQLite save: PASSED")
        print("Replay duplicate prevention: PASSED")
        print("Manual Kafka offset commit: PASSED")
        print("Final unique database records:", count_records(db))
        print("Crash recovery simulation: PASSED")
