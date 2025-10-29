import datetime
from semantic_kernel.functions import kernel_function
from typing import Annotated


class LeaveManagementPlugin:
    """
    Semantic Kernel plugin for managing employee leave actions (Apply, Cancel, or Check Balance).
    """

    initial_leave_balance = {
        "Sick Leave": 10,
        "Casual Leave": 10,
        "Maternity Leave": 10,
        "Unpaid Leave": 10
    }

    available_leave_types = ["Sick Leave", "Casual Leave", "Maternity Leave", "Unpaid Leave"]

    leave_balance = {
        "emp1": {
            "Sick Leave": {"balance": 10, "last_applied": None}, 
            "Casual Leave": {"balance": 8, "last_applied": None}, 
            "Maternity Leave": {"balance": 0, "last_applied": None}, 
            "Unpaid Leave": {"balance": 0, "last_applied": None}
        },
        "emp2": {
            "Sick Leave": {"balance": 5, "last_applied": None}, 
            "Casual Leave": {"balance": 12, "last_applied": None}, 
            "Maternity Leave": {"balance": 0, "last_applied": None}, 
            "Unpaid Leave": {"balance": 0, "last_applied": None}
        },
        "emp3": {
            "Sick Leave": {"balance": 15, "last_applied": None}, 
            "Casual Leave": {"balance": 10, "last_applied": None}, 
            "Maternity Leave": {"balance": 0, "last_applied": None}, 
            "Unpaid Leave": {"balance": 0, "last_applied": None}
        }
    }

    def __init__(self):
        """Initialize the Leave Management Plugin."""
        self.leave_balance = LeaveManagementPlugin.leave_balance
        self.initial_leave_balance = LeaveManagementPlugin.initial_leave_balance
        self.available_leave_types = LeaveManagementPlugin.available_leave_types

    @kernel_function(
        name="apply_leave",
        description="Apply for leave for an employee. Deducts the specified number of days from the employee's leave balance."
    )
    def apply_leave(
        self,
        employee_id: Annotated[str, "The ID of the employee applying for leave"],
        leave_type: Annotated[str, "The type of leave (Sick Leave, Casual Leave, Maternity Leave, or Unpaid Leave)"],
        days: Annotated[int, "Number of leave days to apply for"]
    ) -> str:
        """
        Apply leave for an employee.
        
        Returns:
        - str: Result message indicating success or failure.
        """
        if employee_id not in self.leave_balance:
            return f"Employee {employee_id} not found."

        if leave_type not in self.available_leave_types:
            return f"Invalid leave type. Available types: {', '.join(self.available_leave_types)}"

        if days < 1:
            return "Leave days must be greater than 0."

        if days > self.leave_balance[employee_id][leave_type]["balance"]:
            return f"Insufficient leave balance. Available {leave_type}: {self.leave_balance[employee_id][leave_type]['balance']} days."
        
        self.leave_balance[employee_id][leave_type]["balance"] -= days
        self.leave_balance[employee_id][leave_type]["last_applied"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return f"Leave approved for {employee_id}. Deducted {days} days of {leave_type}. Remaining balance: {self.leave_balance[employee_id][leave_type]['balance']} days. Applied on {self.leave_balance[employee_id][leave_type]['last_applied']}."

    @kernel_function(
        name="cancel_leave",
        description="Cancel previously applied leave for an employee. Adds the specified number of days back to the employee's leave balance."
    )
    def cancel_leave(
        self,
        employee_id: Annotated[str, "The ID of the employee canceling leave"],
        leave_type: Annotated[str, "The type of leave to cancel (Sick Leave, Casual Leave, Maternity Leave, or Unpaid Leave)"],
        days: Annotated[int, "Number of leave days to cancel"]
    ) -> str:
        """
        Cancel leave for an employee.
        
        Returns:
        - str: Result message indicating success or failure.
        """
        if employee_id not in self.leave_balance:
            return f"Employee {employee_id} not found."

        if leave_type not in self.available_leave_types:
            return f"Invalid leave type. Available types: {', '.join(self.available_leave_types)}"

        if days < 1:
            return "Cancel days must be greater than 0."

        used_leave = self.initial_leave_balance[leave_type] - self.leave_balance[employee_id][leave_type]["balance"]

        if days > used_leave:
            return f"Cannot cancel {days} days. Only {used_leave} days have been used for {leave_type}."

        self.leave_balance[employee_id][leave_type]["balance"] += days
        self.leave_balance[employee_id][leave_type]["last_applied"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return f"Leave cancelled for {employee_id}. Added back {days} days of {leave_type}. Updated balance: {self.leave_balance[employee_id][leave_type]['balance']} days. Cancelled on {self.leave_balance[employee_id][leave_type]['last_applied']}."

    @kernel_function(
        name="check_leave_balance",
        description="Check the current leave balance for an employee. Returns all leave types and their remaining balances."
    )
    def check_leave_balance(
        self,
        employee_id: Annotated[str, "The ID of the employee to check leave balance for"]
    ) -> str:
        """
        Check leave balance for an employee.
        
        Returns:
        - str: Leave balance information for all leave types.
        """
        if employee_id not in self.leave_balance:
            return f"Employee {employee_id} not found."

        balance_info = f"Leave balance for {employee_id}:\n"
        for leave_type, info in self.leave_balance[employee_id].items():
            balance_info += f"- {leave_type}: {info['balance']} days"
            if info['last_applied']:
                balance_info += f" (Last action: {info['last_applied']})"
            balance_info += "\n"
        
        return balance_info.strip()

    @kernel_function(
        name="get_available_leave_types",
        description="Get a list of all available leave types in the system."
    )
    def get_available_leave_types(self) -> str:
        """
        Get available leave types.
        
        Returns:
        - str: Comma-separated list of available leave types.
        """
        return f"Available leave types: {', '.join(self.available_leave_types)}"

