import os

import pytest

from ipsolver.l2_tools.implementations import files

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="needs POSIX symlinks or permissions"
)

ESCAPING_CALLS = [
    (files.read_file, {"path": "../escaped.txt"}),
    (files.write_file, {"path": "../escaped.txt", "content": "x"}),
    (files.delete_file, {"path": "../escaped.txt"}),
    (files.create_file, {"path": "../escaped.txt"}),
    (files.create_directory, {"dir_path": "../escaped"}),
    (files.delete_directory, {"dir_path": ".."}),
    (files.list_files_under_dir, {"dir_path": ".."}),
    (files.list_directories_under_dir, {"dir_path": ".."}),
    (files.file_system_under_dir, {"dir_path": ".."}),
    (files.explore_path, {"path": "..", "max_depth": 2}),
]


# --- path safety -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    ESCAPING_CALLS,
    ids=[tool.__name__ for tool, _ in ESCAPING_CALLS],
)
def test_every_tool_refuses_paths_outside_the_workspace(workspace, tool, kwargs):
    assert tool(**kwargs).startswith("Error: Access denied")

    assert not (workspace.parent / "escaped.txt").exists()
    assert not (workspace.parent / "escaped").exists()


def test_absolute_paths_are_accepted_only_inside_the_workspace(workspace, outside):
    (workspace / "inside.txt").write_text("inside")
    (outside / "secret.txt").write_text("secret")

    assert files.read_file(str(workspace / "inside.txt")) == "inside"
    assert files.read_file(str(outside / "secret.txt")).startswith(
        "Error: Access denied"
    )


def test_null_bytes_are_reported_as_errors(workspace):
    assert files.read_file("bad\0name").startswith("Error:")
    assert files.write_file("bad\0name", "x").startswith("Error:")


@posix_only
def test_symlinks_cannot_be_used_to_escape(workspace, outside):
    (outside / "secret.txt").write_text("secret")
    (workspace / "link").symlink_to(outside, target_is_directory=True)

    assert files.read_file("link/secret.txt").startswith("Error: Access denied")
    assert files.write_file("link/new.txt", "x").startswith("Error: Access denied")
    assert not (outside / "new.txt").exists()


def test_git_internals_are_off_limits(workspace):
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("[core]\n")

    assert files.read_file(".git/config").startswith("Error: Access denied")
    assert files.write_file(".git/hooks/pre-commit", "x").startswith(
        "Error: Access denied"
    )
    assert files.delete_directory(".git").startswith("Error: Access denied")
    assert not (workspace / ".git" / "hooks").exists()
    assert (workspace / ".git" / "config").exists()


# --- read_file ---------------------------------------------------------------------


def test_read_file_returns_contents_and_reports_problems(workspace):
    (workspace / "a.txt").write_text("hello")
    (workspace / "folder").mkdir()
    (workspace / "binary.bin").write_bytes(b"\xff\xfe\x00\x80")

    assert files.read_file("a.txt") == "hello"
    assert "does not exist" in files.read_file("missing.txt")
    assert "not a file" in files.read_file("folder")
    assert "not valid UTF-8" in files.read_file("binary.bin")


def test_read_file_truncates_only_files_over_the_limit(workspace, monkeypatch):
    monkeypatch.setattr(files, "MAX_READ_CHARS", 100)
    (workspace / "exact.txt").write_text("a" * 100)
    (workspace / "big.txt").write_text("a" * 150)

    assert files.read_file("exact.txt") == "a" * 100

    truncated = files.read_file("big.txt")
    assert truncated.startswith("a" * 100)
    assert "a" * 101 not in truncated
    assert "Truncated" in truncated


# --- write_file --------------------------------------------------------------------


def test_write_file_creates_parents_then_overwrites(workspace):
    created = files.write_file("deep/dir/f.txt", "one")
    overwritten = files.write_file("deep/dir/f.txt", "three!")

    assert "created" in created and "(3 bytes)" in created
    assert "overwritten" in overwritten and "(6 bytes)" in overwritten
    assert (workspace / "deep/dir/f.txt").read_text() == "three!"


def test_write_file_keeps_content_exactly(workspace):
    content = "windows\r\nunix\nunicode: é ✓\n"

    files.write_file("exact.txt", content)

    assert (workspace / "exact.txt").read_bytes() == content.encode("utf-8")


def test_write_file_leaves_no_temporary_files(workspace):
    files.write_file("f.txt", "one")
    files.write_file("f.txt", "two")

    assert [p.name for p in workspace.iterdir()] == ["f.txt"]


@posix_only
def test_write_file_preserves_permissions_when_overwriting(workspace):
    target = workspace / "script.sh"
    target.write_text("old")
    target.chmod(0o750)

    files.write_file("script.sh", "new")

    assert target.read_text() == "new"
    assert target.stat().st_mode & 0o777 == 0o750


@posix_only
def test_write_file_through_a_symlink_updates_the_target(workspace):
    (workspace / "real.txt").write_text("old")
    (workspace / "alias.txt").symlink_to("real.txt")

    files.write_file("alias.txt", "new")

    assert (workspace / "real.txt").read_text() == "new"
    assert (workspace / "alias.txt").is_symlink()


def test_write_file_refuses_directories_and_unencodable_text(workspace):
    (workspace / "folder").mkdir()
    (workspace / "keep.txt").write_text("keep")

    assert "directory" in files.write_file("folder", "x")
    assert files.write_file("keep.txt", "\ud800").startswith("Error:")
    assert (workspace / "keep.txt").read_text() == "keep"


# --- create_file / create_directory ------------------------------------------------


def test_create_file_makes_empty_file_with_parents(workspace):
    assert "Success" in files.create_file("a/b/new.txt")

    assert (workspace / "a/b/new.txt").read_text() == ""


def test_create_file_never_overwrites(workspace):
    (workspace / "existing.txt").write_text("keep")

    assert "already exists" in files.create_file("existing.txt")
    assert (workspace / "existing.txt").read_text() == "keep"


def test_create_directory_makes_nested_directories(workspace):
    assert "Success" in files.create_directory("a/b/c")

    assert (workspace / "a/b/c").is_dir()


def test_create_directory_reports_existing_paths(workspace):
    (workspace / "folder").mkdir()
    (workspace / "file.txt").write_text("x")

    assert "already exists" in files.create_directory("folder")
    assert "already exists" in files.create_directory("file.txt")


# --- delete_file -------------------------------------------------------------------


def test_delete_file_removes_only_files(workspace):
    (workspace / "a.txt").write_text("x")
    (workspace / "folder").mkdir()

    assert "Success" in files.delete_file("a.txt")
    assert not (workspace / "a.txt").exists()
    assert "does not exist" in files.delete_file("a.txt")
    assert "not a file" in files.delete_file("folder")
    assert (workspace / "folder").is_dir()


@posix_only
def test_delete_file_removes_a_symlink_but_not_its_target(workspace):
    (workspace / "target.txt").write_text("keep")
    (workspace / "alias.txt").symlink_to("target.txt")
    (workspace / "dangling.txt").symlink_to("nowhere.txt")

    assert "Success" in files.delete_file("alias.txt")
    assert "Success" in files.delete_file("dangling.txt")

    assert (workspace / "target.txt").read_text() == "keep"
    assert not (workspace / "alias.txt").is_symlink()
    assert not (workspace / "dangling.txt").is_symlink()


# --- delete_directory --------------------------------------------------------------


def test_delete_directory_removes_nested_trees(workspace):
    (workspace / "a/b/c").mkdir(parents=True)
    (workspace / "a/b/c/deep.txt").write_text("x")
    (workspace / "a/b2").mkdir()
    (workspace / "a/top.txt").write_text("x")
    (workspace / "other.txt").write_text("keep")

    assert "Success" in files.delete_directory("a")

    assert not (workspace / "a").exists()
    assert (workspace / "other.txt").read_text() == "keep"


@pytest.mark.parametrize("target", [".", "", "ABSOLUTE", "sub/.."])
def test_delete_directory_never_deletes_the_workspace_root(workspace, target):
    (workspace / "sub").mkdir()
    (workspace / "important.txt").write_text("keep")
    path = str(workspace) if target == "ABSOLUTE" else target

    assert "workspace root" in files.delete_directory(path)

    assert (workspace / "important.txt").read_text() == "keep"
    assert (workspace / "sub").is_dir()


def test_delete_directory_reports_bad_targets(workspace):
    (workspace / "file.txt").write_text("x")

    assert "does not exist" in files.delete_directory("missing")
    assert "not a directory" in files.delete_directory("file.txt")


@posix_only
def test_delete_directory_never_follows_symlinks(workspace, outside):
    (outside / "keep.txt").write_text("keep")
    (workspace / "folder").mkdir()
    (workspace / "folder" / "link").symlink_to(outside, target_is_directory=True)
    (workspace / "direct-link").symlink_to(outside, target_is_directory=True)

    assert "symbolic link" in files.delete_directory("direct-link")
    assert "Success" in files.delete_directory("folder")

    assert (outside / "keep.txt").read_text() == "keep"
    assert (workspace / "direct-link").is_symlink()


# --- listings ----------------------------------------------------------------------


def test_listings_use_paths_relative_to_the_workspace(workspace):
    (workspace / "sub" / "inner").mkdir(parents=True)
    (workspace / "sub" / "a.txt").write_text("x")
    (workspace / "sub" / "inner" / "b.txt").write_text("x")
    (workspace / "top.txt").write_text("x")

    listed_files = files.list_files_under_dir("sub").splitlines()
    listed_directories = files.list_directories_under_dir(".").splitlines()

    assert sorted(listed_files) == ["-> sub/a.txt", "-> sub/inner/b.txt"]
    assert listed_directories == ["/ sub", "/ sub/inner"]


def test_listings_skip_git_internals(workspace):
    (workspace / ".git" / "objects").mkdir(parents=True)
    (workspace / ".git" / "config").write_text("x")
    (workspace / "visible.txt").write_text("x")

    assert files.list_files_under_dir(".") == "-> visible.txt"
    assert "git" not in files.list_directories_under_dir(".")


def test_listings_report_empty_missing_and_non_directories(workspace):
    (workspace / "empty").mkdir()
    (workspace / "file.txt").write_text("x")

    assert "No files found" in files.list_files_under_dir("empty")
    assert "No directories found" in files.list_directories_under_dir("empty")
    assert "does not exist" in files.list_files_under_dir("missing")
    assert "not a directory" in files.list_files_under_dir("file.txt")
    assert "not a directory" in files.list_directories_under_dir("file.txt")


def test_listings_are_capped(workspace, monkeypatch):
    monkeypatch.setattr(files, "MAX_LISTED_ENTRIES", 3)
    for index in range(5):
        (workspace / f"f{index}.txt").write_text("x")

    lines = files.list_files_under_dir(".").splitlines()

    assert len([line for line in lines if line.startswith("->")]) == 3
    assert "Truncated" in lines[-1]


def test_listings_work_when_the_workspace_setting_is_not_normalised(
    workspace, monkeypatch
):
    # A path with '..' used to break relative_to() against the unresolved setting.
    (workspace / "sub").mkdir()
    (workspace / "file.txt").write_text("x")
    monkeypatch.setattr(files, "WORKSPACE_PATH", str(workspace / "sub" / ".."))

    assert files.list_files_under_dir(".") == "-> file.txt"
    assert files.list_directories_under_dir(".") == "/ sub"


@posix_only
def test_listings_do_not_follow_symlinked_directories(workspace, outside):
    (outside / "secret.txt").write_text("x")
    (workspace / "real.txt").write_text("x")
    (workspace / "loop").symlink_to(workspace, target_is_directory=True)
    (workspace / "escape").symlink_to(outside, target_is_directory=True)

    listed_files = files.list_files_under_dir(".")
    listed_directories = files.list_directories_under_dir(".")

    assert listed_files == "-> real.txt"
    assert sorted(listed_directories.splitlines()) == ["/ escape", "/ loop"]


# --- trees -------------------------------------------------------------------------


def test_tree_wraps_output_in_a_passthrough_code_block(workspace):
    (workspace / "sub").mkdir()
    (workspace / "sub" / "nested.txt").write_text("x")
    (workspace / "top.txt").write_text("x")

    result = files.file_system_under_dir(".")

    assert result.startswith("If you show the directory structure")
    assert result.count("```") == 2
    for name in ("sub/", "nested.txt", "top.txt"):
        assert name in result
    assert result == files.explore_path(".", 5)


def test_tree_lists_directories_before_files(workspace):
    (workspace / "a_file.txt").write_text("x")
    (workspace / "z_dir").mkdir()

    result = files.explore_path(".", 1)

    assert result.index("z_dir") < result.index("a_file.txt")


def test_tree_skips_git_internals(workspace):
    (workspace / ".git").mkdir()
    (workspace / "visible.txt").write_text("x")

    result = files.explore_path(".", 2)

    assert "visible.txt" in result
    assert ".git" not in result


def test_tree_depth_limits_what_is_shown(workspace):
    (workspace / "dir1" / "dir2").mkdir(parents=True)

    result = files.explore_path(".", 1)

    assert "dir1" in result
    assert "dir2" not in result


def test_tree_depth_is_clamped_to_a_sane_range(workspace):
    nested = workspace.joinpath(*[f"level{index}" for index in range(12)])
    nested.mkdir(parents=True)
    (workspace / "top.txt").write_text("x")

    shallow = files.explore_path(".", 0)
    deep = files.explore_path(".", 999)

    assert "top.txt" in shallow
    assert "level0" in shallow
    assert "level1" not in shallow
    assert "level9" in deep
    assert "level10" not in deep


def test_tree_is_capped(workspace, monkeypatch):
    monkeypatch.setattr(files, "MAX_TREE_ENTRIES", 5)
    for index in range(20):
        (workspace / f"f{index:02}.txt").write_text("x")

    result = files.explore_path(".", 2)

    assert result.count("📄") == 5
    assert "truncated" in result


def test_tree_reports_bad_targets(workspace):
    (workspace / "file.txt").write_text("x")

    assert "does not exist" in files.explore_path("missing", 2)
    assert "is a file" in files.explore_path("file.txt", 2)
    assert "does not exist" in files.file_system_under_dir("missing")


def test_tree_shows_names_literally(workspace):
    (workspace / "[bold]styled[red].txt").write_text("x")

    assert "[bold]styled[red].txt" in files.file_system_under_dir(".")


@posix_only
def test_tree_does_not_expand_emoji_codes_in_names(workspace):
    (workspace / ":smile:.txt").write_text("x")

    assert ":smile:.txt" in files.file_system_under_dir(".")


def test_tree_fence_cannot_be_closed_by_a_file_name(workspace):
    (workspace / "evil```name.txt").write_text("x")

    lines = files.file_system_under_dir(".").splitlines()

    assert lines.count("````") == 2


@posix_only
def test_tree_shows_symlinks_without_following_them(workspace, outside):
    (outside / "secret.txt").write_text("x")
    (workspace / "link").symlink_to(outside, target_is_directory=True)

    result = files.file_system_under_dir(".")

    assert "link ->" in result
    assert "secret.txt" not in result
