---
title: "Low-Level Design"
date: 2026-12-02
summary: "OOP foundations, SOLID, the design patterns that show up in interviews, concurrency, and the classic LLD and machine coding problems: LRU cache, parking lot, elevator, vending machine, Splitwise, BookMyShow, and more. All code in Python."
tags: [Low-Level Design, OOP, SOLID, Design Patterns, Concurrency, Machine Coding]
---

How a vague product ask becomes classes, interfaces, and clear responsibilities. System design asks whether the system survives the load. Low-level design asks whether the code survives the next requirement.

Two references for everything below: [refactoring.guru](https://refactoring.guru) for patterns and [awesome-low-level-design](https://github.com/ashishps1/awesome-low-level-design) for worked problems.

**Map of this document:**

- **Part I, Foundations:** The LLD Interview Framework · Machine Coding Rounds · OOP Building Blocks · Class Relationships and UML · SOLID
- **Part II, Creational Patterns:** Singleton · Factory · Builder
- **Part III, Structural Patterns:** Adapter · Decorator · Facade · Proxy · Composite
- **Part IV, Behavioral Patterns:** Strategy · Observer · State · Command · Template Method · Chain of Responsibility
- **Part V, Concurrency:** Threads, Locks, and Race Conditions · Thread-Safe Building Blocks · Producer-Consumer
- **Part VI, Classic Problems:** LRU Cache · Parking Lot · Elevator System · Library Management · Vending Machine · ATM · Splitwise · BookMyShow · Rate Limiter · Pub-Sub · In-Memory KV Store with TTL · Tic-Tac-Toe · Snake and Ladder · Logger
- **Part VII, Revision:** Pattern Picker

---

# The LLD Interview Framework

An LLD round is 45 to 60 minutes. The interviewer is not checking whether you remember a reference solution. They are checking whether you can turn an ambiguous prompt into a clean model, and whether that model bends when they add a requirement halfway through.

| Step                      | Time      | What you produce                                         |
| ------------------------- | --------- | -------------------------------------------------------- |
| 1. Clarify requirements   | 5 min     | Must-have use cases, and an explicit out-of-scope list   |
| 2. Find the entities      | 5 min     | Nouns become classes, verbs become methods               |
| 3. Map the relationships  | 5 min     | A text class diagram with multiplicities                 |
| 4. Define the interfaces  | 5 min     | Public method signatures for the core classes            |
| 5. Code the core flow     | 20 min    | A working happy path                                     |
| 6. Extend and harden      | 5-10 min  | Edge cases, concurrency, the interviewer's new twist     |

**1. Clarify.** Ask until the problem is small enough to finish. For a parking lot:

- Multiple floors? Which vehicle types, and which spot sizes?
- How is the fee computed: flat, hourly, by vehicle type?
- Multiple entry and exit gates at once? (This is the concurrency question in disguise.)
- Payments in scope, or just "compute the fee"?

Then say out loud what you are **not** building. "No payments, no reservations, single lot" saves you 15 minutes.

**2. Entities.** Underline the nouns in the requirements: lot, floor, spot, vehicle, ticket, gate. Each verb ("park", "unpark", "pay") becomes a method on whichever class owns the data it needs.

**3. Relationships.** Who owns whom, and how many. See [Class Relationships and UML](#class-relationships-and-uml).

**4. Interfaces.** Write signatures before bodies. `park(vehicle) -> Ticket` and `unpark(ticket) -> float` tell the interviewer more than 50 lines of half-finished code.

**5. Code.** Happy path first, end to end. A finished simple design beats an unfinished clever one.

**6. Harden.** Full lot, invalid ticket, two cars racing for the last spot. Then expect the twist ("now add electric charging spots") and show the change touches one new class, not ten `if` statements.

What interviewers grade:

| They look for                                          | Red flags                                           |
| ------------------------------------------------------ | --------------------------------------------------- |
| Clarifying questions before drawing anything           | Jumping into code in minute two                     |
| Small classes with one job each                        | One `ParkingLotManager` god class                   |
| Variation behind interfaces (pricing, dispatch, split) | `if vehicle_type == "car"` chains everywhere        |
| Naming patterns only where they fit                    | Forcing six patterns into a tic-tac-toe             |
| Thinking about concurrency when shared state exists    | Ignoring two threads booking the same seat          |
| Explaining trade-offs out loud                         | Silent coding                                       |

---

# Machine Coding Rounds

A machine coding round (Flipkart, Uber, Swiggy, Atlassian, Razorpay) gives you a written problem and 60 to 120 minutes to produce **working** code on your own machine, followed by a review where the interviewer reads it and adds a requirement. The bar is different from a whiteboard LLD round: code that does not run scores close to zero, no matter how good the diagram was.

Time split for a 90-minute round:

| Minutes | Activity                                                        |
| ------- | --------------------------------------------------------------- |
| 0-10    | Read, list requirements, decide what is out of scope            |
| 10-20   | Entities, relationships, the 2-3 interfaces where variation is  |
| 20-70   | Code models, then services, then the driver                     |
| 70-80   | Run the demo, fix bugs, handle invalid input                    |
| 80-90   | Refactor names, remove duplication, add a test if time remains  |

A layout that reviews well:

```
splitwise/
  models/          user.py  expense.py  split.py
  strategies/      equal_split.py  exact_split.py  percent_split.py
  repositories/    user_repository.py  expense_repository.py   (in-memory dicts)
  services/        expense_service.py  balance_service.py
  exceptions.py    InvalidSplitError, UserNotFoundError
  main.py          driver that runs the demo commands from the problem statement
```

Rules that keep you safe:

- **In-memory storage behind a repository class.** No database, but the interviewer can see where one would plug in.
- **No frameworks.** Plain Python classes, `dataclass`, `Enum`, `abc`.
- **Custom exceptions** for invalid input instead of printing and returning `None`.
- **A driver** that runs the exact sample input from the problem and prints the expected output.
- **Get it running early**, then improve. A working version at minute 60 is insurance.

Common ways to fail: designing for 40 minutes and coding nothing, one class that does everything, hardcoding types in `if/elif` so the follow-up requirement needs edits everywhere, and having no demo to show.

---

# OOP Building Blocks

The Python toolkit you will use in every problem:

| Tool                           | Use it for                                                     |
| ------------------------------ | -------------------------------------------------------------- |
| `@dataclass`                   | Plain data holders: `Ticket`, `Expense`, `Seat`                |
| `Enum`                         | Closed sets: `VehicleType`, `Direction`, `SeatStatus`          |
| `ABC` + `@abstractmethod`      | Interfaces you want enforced at instantiation                  |
| `typing.Protocol`              | Interfaces by shape (duck typing that the type checker sees)   |
| `@property`                    | Read-only or validated attributes                              |
| `_name` / `__name`             | "Internal" by convention / name-mangled                        |

**The four pillars, one line each:**

- **Encapsulation:** an object guards its own state; outsiders go through methods that keep invariants true.
- **Abstraction:** callers see *what* an object does, not *how*.
- **Inheritance:** a subclass reuses and specializes a parent ("is-a").
- **Polymorphism:** one call, different behavior depending on the object behind it.

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class VehicleType(Enum):
    BIKE = 1
    CAR = 2
    TRUCK = 3


class Vehicle(ABC):                          # abstraction
    def __init__(self, plate: str):
        self._plate = plate                  # encapsulation: internal by convention

    @property
    def plate(self) -> str:                  # read-only from outside
        return self._plate

    @property
    @abstractmethod
    def type(self) -> VehicleType: ...


class Car(Vehicle):                          # inheritance
    @property
    def type(self) -> VehicleType:
        return VehicleType.CAR


class Truck(Vehicle):
    @property
    def type(self) -> VehicleType:
        return VehicleType.TRUCK


def describe(v: Vehicle) -> str:             # polymorphism: works for any Vehicle
    return f"{v.plate} is a {v.type.name}"
```

**Composition over inheritance.** Inheritance is a compile-time, all-or-nothing bet. Say notifications can go by email or SMS, and can be normal or urgent. With inheritance you end up with `EmailNotification`, `SmsNotification`, `UrgentEmailNotification`, `UrgentSmsNotification`, and every new channel doubles the classes. With composition the notification *has* a sender, and the two dimensions vary independently:

```python
class Sender(ABC):
    @abstractmethod
    def send(self, to: str, body: str) -> None: ...


class EmailSender(Sender):
    def send(self, to: str, body: str) -> None:
        print(f"email to {to}: {body}")


class SmsSender(Sender):
    def send(self, to: str, body: str) -> None:
        print(f"sms to {to}: {body}")


@dataclass
class Notification:
    sender: Sender
    urgent: bool = False

    def notify(self, to: str, body: str) -> None:
        prefix = "[URGENT] " if self.urgent else ""
        self.sender.send(to, prefix + body)


Notification(SmsSender(), urgent=True).notify("+1-555-0100", "Server down")
```

Use inheritance when the "is-a" is true and stable (a `Car` is a `Vehicle`). Use composition when you are really saying "has a" or "can do", or when behavior should be swappable at runtime.

---

# Class Relationships and UML

Six relationships cover every LLD diagram. The two people mix up are aggregation and composition, and the difference is lifetime: who creates the part, and does it die with the whole.

| Relationship    | Meaning                         | Lifetime                         | Example                    |
| --------------- | ------------------------------- | -------------------------------- | -------------------------- |
| Association     | A knows about B                 | Independent                      | Driver ↔ Car               |
| Aggregation     | A has B, B can live alone       | B outlives A                     | Team has Players           |
| Composition     | A owns B, B is part of A        | B dies with A                    | ParkingLot owns Floors     |
| Inheritance     | A is a B                        | n/a                              | Car is a Vehicle           |
| Realization     | A implements interface B        | n/a                              | EmailSender implements Sender |
| Dependency      | A uses B briefly                | B only inside one method         | Checkout uses a Coupon arg |

Notation you can type in an interview:

```
Association      A ─────────> B
Aggregation      A ◇───────── B
Composition      A ◆───────── B
Inheritance      A ─────────▷ B      A is a B
Realization      A - - - - -▷ B      A implements B
Dependency       A - - - - -> B      A uses B in a method

Multiplicity     1    0..1    *    1..*
```

In Python the difference shows up in the constructor:

```python
class Floor:
    def __init__(self, number: int, num_spots: int):
        self.number = number
        self.spots = [Spot(i) for i in range(num_spots)]   # composition: Floor creates its Spots


class Team:
    def __init__(self, players: list["Player"]):
        self.players = players                            # aggregation: Players exist outside the Team
```

A box diagram, for when you have a whiteboard:

```
┌──────────────────────────┐
│ ParkingLot               │
├──────────────────────────┤
│ - floors: list[Floor]    │
│ - pricing: PricingPolicy │
├──────────────────────────┤
│ + park(v) -> Ticket      │
│ + unpark(t) -> float     │
└──────────────────────────┘
```

And the fast version, which is usually enough:

```
ParkingLot  ◆── 1..*  Floor  ◆── 1..*  Spot
Spot        ───> 0..1 Vehicle
Car, Bike, Truck ───▷ Vehicle
ParkingLot  ───> 1    PricingPolicy  ◁- - -  HourlyPricing, FlatPricing
```

---

# SOLID

Five principles that all push toward the same thing: when a requirement changes, you should edit one small place, not hunt through the codebase. Each one below is shown as a bad design, the smell that gives it away, and the refactor.

## Single Responsibility

**A class should have one reason to change.** "Reason to change" means one stakeholder or one axis of change, not "one method".

```python
class Invoice:
    def __init__(self, items: list[tuple[str, float, int]]):
        self.items = items                                   # (name, price, qty)

    def total(self) -> float:
        return sum(price * qty for _, price, qty in self.items)

    def print_invoice(self) -> None:
        for name, price, qty in self.items:
            print(f"{name:<20} {qty} x {price:.2f}")
        print(f"TOTAL {self.total():.2f}")

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(repr(self.items))
```

Three reasons to change live in one class: pricing rules (finance), output format (UI), and storage (infrastructure). A change to the PDF layout risks breaking the tax math.

```python
class Invoice:
    def __init__(self, items: list[tuple[str, float, int]]):
        self.items = items

    def total(self) -> float:
        return sum(price * qty for _, price, qty in self.items)


class InvoicePrinter:
    def print(self, invoice: Invoice) -> None:
        for name, price, qty in invoice.items:
            print(f"{name:<20} {qty} x {price:.2f}")
        print(f"TOTAL {invoice.total():.2f}")


class InvoiceRepository:
    def __init__(self, path: str):
        self.path = path

    def save(self, invoice: Invoice) -> None:
        with open(self.path, "w") as f:
            f.write(repr(invoice.items))
```

**Smell:** a class name ending in `Manager` or `Handler`, or a description that needs the word "and".

## Open/Closed

**Open for extension, closed for modification.** Adding a new behavior should mean adding a new class, not editing a working one.

```python
class DiscountCalculator:
    def discount(self, customer_type: str, amount: float) -> float:
        if customer_type == "regular":
            return 0.0
        elif customer_type == "premium":
            return amount * 0.10
        elif customer_type == "vip":
            return amount * 0.20
        raise ValueError(customer_type)
```

Every new customer tier reopens this method, and every reopen can break the tiers that already worked.

```python
from abc import ABC, abstractmethod


class DiscountPolicy(ABC):
    @abstractmethod
    def discount(self, amount: float) -> float: ...


class NoDiscount(DiscountPolicy):
    def discount(self, amount: float) -> float:
        return 0.0


class PercentDiscount(DiscountPolicy):
    def __init__(self, rate: float):
        self.rate = rate

    def discount(self, amount: float) -> float:
        return amount * self.rate


class Checkout:
    def __init__(self, policy: DiscountPolicy):
        self.policy = policy

    def total(self, amount: float) -> float:
        return amount - self.policy.discount(amount)


Checkout(PercentDiscount(0.20)).total(100.0)    # 80.0
```

A festival sale is now one new `DiscountPolicy` subclass, and `Checkout` is never touched. This is the [Strategy](#strategy) pattern, and it is the most common way OCP shows up in interviews.

**Smell:** `if/elif` or `match` on a type string that keeps growing.

## Liskov Substitution

**A subclass must work anywhere its parent is expected, without the caller noticing.** Inheritance is a promise about behavior, not just a way to reuse code.

```python
class Rectangle:
    def __init__(self, w: float, h: float):
        self.w, self.h = w, h

    def set_width(self, w: float) -> None:
        self.w = w

    def set_height(self, h: float) -> None:
        self.h = h

    def area(self) -> float:
        return self.w * self.h


class Square(Rectangle):
    def set_width(self, w: float) -> None:
        self.w = self.h = w

    def set_height(self, h: float) -> None:
        self.w = self.h = h


def resize(r: Rectangle) -> None:
    r.set_width(5)
    r.set_height(4)
    assert r.area() == 20        # passes for Rectangle, fails for Square (16)
```

Mathematically a square is a rectangle. Behaviorally it is not, because a `Rectangle` promises that width and height change independently, and `Square` breaks that promise. The fix is to stop pretending one is the other:

```python
class Shape(ABC):
    @abstractmethod
    def area(self) -> float: ...


@dataclass(frozen=True)
class Rectangle(Shape):
    w: float
    h: float

    def area(self) -> float:
        return self.w * self.h


@dataclass(frozen=True)
class Square(Shape):
    side: float

    def area(self) -> float:
        return self.side ** 2
```

The rules a subclass must follow:

- It cannot **demand more** of its inputs than the parent (no stricter preconditions).
- It cannot **promise less** about its outputs (no weaker postconditions).
- It must keep the parent's **invariants** true.
- It must not throw **new kinds of exceptions** callers are not ready for.

**Smell:** an override that raises `NotImplementedError`, or callers doing `isinstance(x, Square)` to special-case a subclass.

## Interface Segregation

**No class should be forced to implement methods it does not use.** Prefer several small interfaces over one fat one.

```python
class Machine(ABC):
    @abstractmethod
    def print(self, doc: str) -> None: ...
    @abstractmethod
    def scan(self, doc: str) -> None: ...
    @abstractmethod
    def fax(self, doc: str) -> None: ...


class BasicPrinter(Machine):
    def print(self, doc: str) -> None:
        print(f"printing {doc}")

    def scan(self, doc: str) -> None:
        raise NotImplementedError          # forced to lie about what it can do

    def fax(self, doc: str) -> None:
        raise NotImplementedError
```

```python
class Printer(ABC):
    @abstractmethod
    def print(self, doc: str) -> None: ...


class Scanner(ABC):
    @abstractmethod
    def scan(self, doc: str) -> None: ...


class BasicPrinter(Printer):
    def print(self, doc: str) -> None:
        print(f"printing {doc}")


class OfficeMachine(Printer, Scanner):
    def print(self, doc: str) -> None:
        print(f"printing {doc}")

    def scan(self, doc: str) -> None:
        print(f"scanning {doc}")
```

Code that only prints now depends on `Printer` and never sees `scan`. Note that the ISP violation also caused an LSP violation: the fat interface pushed `BasicPrinter` into raising `NotImplementedError`. The principles reinforce each other.

**Smell:** empty or `raise NotImplementedError` method bodies in a concrete class.

## Dependency Inversion

**High-level code should depend on abstractions, not on concrete low-level classes.** Business logic decides what it needs; infrastructure plugs in.

```python
class EmailSender:
    def send(self, to: str, body: str) -> None:
        print(f"email to {to}: {body}")


class OrderService:
    def __init__(self):
        self.sender = EmailSender()            # hardwired to one implementation

    def place(self, order_id: str, email: str) -> None:
        # ... save the order ...
        self.sender.send(email, f"Order {order_id} placed")
```

Switching to SMS means editing `OrderService`, and testing it sends real emails.

```python
class Notifier(ABC):
    @abstractmethod
    def send(self, to: str, body: str) -> None: ...


class EmailNotifier(Notifier):
    def send(self, to: str, body: str) -> None:
        print(f"email to {to}: {body}")


class OrderService:
    def __init__(self, notifier: Notifier):    # injected abstraction
        self.notifier = notifier

    def place(self, order_id: str, contact: str) -> None:
        self.notifier.send(contact, f"Order {order_id} placed")


class FakeNotifier(Notifier):
    def __init__(self):
        self.sent: list[tuple[str, str]] = []

    def send(self, to: str, body: str) -> None:
        self.sent.append((to, body))


fake = FakeNotifier()
OrderService(fake).place("A1", "x@y.com")
assert fake.sent == [("x@y.com", "Order A1 placed")]
```

Two terms that get mixed up: **dependency inversion** is the principle (depend on the abstraction), and **dependency injection** is the technique (pass the dependency in through the constructor). Injection is how you achieve inversion.

**Smell:** a constructor that calls `SomeConcreteClass()` for anything that talks to the outside world (network, disk, clock, randomness).

## SOLID on one screen

| Principle             | One line                                  | Smell                                     | Usual fix                       |
| --------------------- | ----------------------------------------- | ----------------------------------------- | ------------------------------- |
| Single Responsibility | One reason to change                      | `Manager` classes, "does X and Y"         | Split by axis of change         |
| Open/Closed           | Add classes, don't edit working ones      | Growing `if/elif` on type                 | Strategy / polymorphism         |
| Liskov Substitution   | Subclass works wherever parent does       | Overrides that raise, `isinstance` checks | Rework the hierarchy            |
| Interface Segregation | Small, focused interfaces                 | Stub methods in concrete classes          | Split the interface             |
| Dependency Inversion  | Depend on abstractions                    | `new` of infrastructure in constructors   | Inject an interface             |

SOLID is a tool for the parts of the design that actually vary. Wrapping a one-line `max()` call in an interface with a factory is not good design, it is noise. In an interview, apply it where the interviewer is likely to add a requirement (pricing, dispatch, split rules, notification channels) and keep everything else simple.

---

# Singleton

---

# Factory

---

# Builder

---

# Adapter

---

# Decorator

---

# Facade

---

# Proxy

---

# Composite

---

# Strategy

---

# Observer

---

# State

---

# Command

---

# Template Method

---

# Chain of Responsibility

---

# Threads, Locks, and Race Conditions

---

# Thread-Safe Building Blocks

---

# Producer-Consumer

---

# LRU Cache

---

# Parking Lot

---

# Elevator System

---

# Library Management System

---

# Vending Machine

---

# ATM

---

# Splitwise

---

# BookMyShow

---

# Rate Limiter

---

# Pub-Sub

---

# In-Memory KV Store with TTL

---

# Tic-Tac-Toe

---

# Snake and Ladder

---

# Logger

---

# Pattern Picker
