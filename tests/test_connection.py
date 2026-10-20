import pytest

from ipsolver.l1_connection_shell.connection import Connection


def test_establish_ollama():
    connection = Connection.establish_ollama()
    assert connection.host == "localhost"
    assert connection.port == 7869
    connection.close()


def test_establish_sandbox():
    connection = Connection.establish_sandbox()
    assert connection.host == "localhost"
    assert connection.port == 7868
    connection.close()


@pytest.mark.skip(reason="Not implemented yet")
def test_send_request():
    # TODO
    pass


def main():
    test_establish_ollama()
    test_establish_sandbox()
    test_send_request()


if __name__ == "__main__":
    main()
