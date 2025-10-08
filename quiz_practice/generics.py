from typing import TypeVar, Generic, List

T = TypeVar('T')  # Define a type variable

class Box(Generic[T]):
    def __init__(self, content: T):
        self.content = content
    
    def get_content(self) -> T:
        return self.content

# Usage
int_box = Box(42)          # Type: Box[int]
str_box = Box("hello")     # Type: Box[str]


print(int_box.content)
print(str_box.content)