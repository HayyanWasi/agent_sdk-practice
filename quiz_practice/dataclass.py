from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Person:
    name: str 
    age: int 
    email: str | None = None
    tags: list[str] = field(default_factory=True)

    def is_adult(self)-> bool:
        return self.age>18
    
def demo_code():
    person1 = Person(name="Hayyan", age=19, tags=["hello", "world"])
    print(f"Is {person1.name} an adult {person1.is_adult()}")

if __name__ == "__main__":
    demo_code()


# @dataclass(kw_only=True)
# class Employee:
#     name: str
#     id: int
#     department: str = "Engineering"

# # Must use keywords
# emp = Employee(name="Zain", id=101)
# print(f"Name: {emp.name} Id: {emp.id} department: {emp.department}")



@dataclass
class Base:
    id: int

@dataclass
class Derived(Base):
    name: str

# Field order: id (from Base) then name (from Derived)
obj = Derived( name="Ali", id=1)
print(obj.id)
print(obj.name)